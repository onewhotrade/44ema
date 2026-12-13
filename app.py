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


def build_backtest(frames: dict[str, pd.DataFrame], ma_type: str, slope_days: int,
                   support_pct: float, max_distance_pct: float, exit_policy: str,
                   target_r: float, max_holding: int, friction_bps: float) -> pd.DataFrame:
    trades = []
    for symbol, source in frames.items():
        d = source.copy()
        d["MA44"] = (d["Close"].rolling(44).mean() if ma_type == "SMA"
                     else d["Close"].ewm(span=44, adjust=False).mean())
        d["Slope"] = d["MA44"] / d["MA44"].shift(slope_days) - 1
        d["LowDistance"] = d["Low"] / d["MA44"] - 1
        d["CloseDistance"] = d["Close"] / d["MA44"] - 1
        setup = (
            (d["Slope"] > 0)
            & (d["Close"] > d["Open"])
            & (d["LowDistance"] >= -support_pct / 100)
            & (d["LowDistance"] <= support_pct / 100)
            & (d["Close"] > d["MA44"])
            & (d["CloseDistance"] >= 0)
            & (d["CloseDistance"] <= max_distance_pct / 100)
        ).fillna(False).to_numpy()

        i = 44 + slope_days
        while i < len(d) - 1:
            if not setup[i]:
                i += 1
                continue

            setup_bar = d.iloc[i]
            entry_idx = i + 1
            entry_bar = d.iloc[entry_idx]
            trigger = float(setup_bar["High"])
            stop = float(setup_bar["Low"])
            if float(entry_bar["High"]) < trigger:
                i += 1
                continue

            entry = max(float(entry_bar["Open"]), trigger)
            initial_risk = entry - stop
            if initial_risk <= 0:
                i += 1
                continue
            target = entry + target_r * initial_risk if exit_policy == "Stop or fixed R target" else None

            last_idx = min(len(d) - 1, entry_idx + max_holding - 1)
            exit_idx = last_idx
            exit_price = float(d.iloc[last_idx]["Close"])
            exit_reason = "End of data" if last_idx == len(d) - 1 and last_idx - entry_idx + 1 < max_holding else "Max holding period"

            for k in range(entry_idx, last_idx + 1):
                bar = d.iloc[k]
                # Daily candles do not reveal whether the stop or target traded first.
                # When both levels are touched, this conservative simulation assumes the stop first.
                if k > entry_idx and float(bar["Open"]) <= stop:
                    exit_idx, exit_price, exit_reason = k, float(bar["Open"]), "Gap through stop"
                    break
                if float(bar["Low"]) <= stop:
                    exit_idx, exit_price, exit_reason = k, stop, "Stop"
                    break
                if target is not None:
                    if float(bar["High"]) >= target:
                        exit_idx = k
                        exit_price = max(float(bar["Open"]), target) if k > entry_idx else target
                        exit_reason = f"{target_r:g}R target"
                        break
                elif float(bar["Close"]) < float(bar["MA44"]):
                    exit_idx, exit_price, exit_reason = k, float(bar["Close"]), "Close below 44 MA"
                    break

            entry_date, exit_date = d.index[entry_idx], d.index[exit_idx]
            gross_return_pct = (exit_price / entry - 1) * 100
            net_return_pct = gross_return_pct - friction_bps / 100
            risk_pct = initial_risk / entry * 100
            net_r = net_return_pct / risk_pct if risk_pct else 0
            trades.append({
                "Symbol": symbol,
                "Setup date": d.index[i].strftime("%Y-%m-%d"),
                "Entry date": entry_date.strftime("%Y-%m-%d"),
                "Exit date": exit_date.strftime("%Y-%m-%d"),
                "Entry (₹)": entry,
                "Stop (₹)": stop,
                "Target (₹)": target,
                "Exit (₹)": exit_price,
                "Exit reason": exit_reason,
                "Holding sessions": exit_idx - entry_idx + 1,
                "Net return / %": net_return_pct,
                "Net result / R": net_r,
                "Exit year": exit_date.year,
            })
            i = exit_idx + 1

    result = pd.DataFrame(trades)
    if not result.empty:
        result = result.sort_values(["Exit date", "Symbol"]).reset_index(drop=True)
    return result


def summarize_trades(group: pd.DataFrame) -> dict[str, float]:
    outcomes = group["Net result / R"].astype(float)
    wins = outcomes[outcomes > 0]
    losses = outcomes[outcomes < 0]
    cumulative_r = outcomes.cumsum()
    drawdown_r = cumulative_r.cummax().clip(lower=0) - cumulative_r
    profit_factor = wins.sum() / abs(losses.sum()) if not losses.empty else float("inf")
    return {
        "Trades": int(len(group)),
        "Win rate / %": float((outcomes > 0).mean() * 100),
        "Avg result / R": float(outcomes.mean()),
        "Net result / R": float(outcomes.sum()),
        "Profit factor": float(profit_factor),
        "Max drawdown / R": float(drawdown_r.max()),
        "Avg net return / %": float(group["Net return / %"].mean()),
        "Avg holding sessions": float(group["Holding sessions"].mean()),
    }


st.title("44 MA Scanner")
st.caption("Daily swing setups · rule based watchlist · decisions stay with you")

with st.sidebar:
    st.header("Scanner settings")
    universe = st.selectbox("Stock universe", ["F&O stocks", "Nifty 100", "Custom symbols"])
    custom = st.text_area("Custom symbols (comma separated)", "RELIANCE, HDFCBANK, INFY") if universe == "Custom symbols" else ""
    ma_type = st.selectbox("44-period average", ["SMA", "EMA"], help="Choose the average used by your version of the setup.")
    slope_days = st.slider("Upward slope lookback (sessions)", 3, 15, 5)
    support_pct = st.slider("Support touch tolerance (%)", 0.0, 3.0, 1.0, 0.1)
    max_distance_pct = st.slider("Maximum close above MA (%)", 0.5, 8.0, 3.0, 0.5)
    lookback = st.selectbox("Daily price history", ["1y", "2y", "5y"], index=0)
    refresh = st.button("Refresh data", type="primary", width="stretch")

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

view = st.radio("View", ["Scanner", "Backtest"], horizontal=True, label_visibility="collapsed")
with st.spinner(f"Loading {lookback} of daily candles for {len(symbols)} symbols…"):
    frames = download_history(tuple(symbols), lookback)

if not frames:
    st.error("No daily candles were returned. Check the symbols or try again later.")
    st.stop()

latest = max(frame.index[-1] for frame in frames.values())
st.caption(f"Latest candle in data: {latest:%d %b %Y} · Data provider: Yahoo Finance · Daily bars refresh after close; cached up to 15 minutes.")

if view == "Scanner":
    matches, eligible = scan(frames, ma_type, slope_days, support_pct, max_distance_pct)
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
            }, hide_index=True, width="stretch",
        )
        st.download_button("Download matches as CSV", matches.to_csv(index=False), "44ma_matches.csv", "text/csv")
else:
    st.subheader("Historical backtest")
    exit_policy = st.selectbox("Exit rule", ["Stop or close below 44 MA", "Stop or fixed R target"])
    backtest_col1, backtest_col2, backtest_col3 = st.columns(3)
    target_r = backtest_col1.slider("Target (R)", 1.0, 5.0, 2.0, 0.5, disabled=exit_policy != "Stop or fixed R target")
    max_holding = backtest_col2.slider("Maximum holding sessions", 5, 120, 60, 5)
    friction_bps = backtest_col3.number_input("Round-trip friction (bps)", min_value=0.0, max_value=500.0, value=0.0, step=5.0, help="Enter your estimated total slippage and costs for a completed trade. 100 bps = 1%.")

    with st.expander("Backtest assumptions", expanded=False):
        st.markdown(
            "- A setup is evaluated at the daily close using the same 44 MA, rising slope, green candle, support tolerance, and extension filters as the scanner.\n"
            "- Entry is allowed only in the next session when price reaches the setup candle high. If that session opens above the trigger, entry is modeled at the open.\n"
            "- The initial stop is the setup candle low. Positions exit on the selected rule or at the holding limit.\n"
            "- Daily candles cannot show which level traded first. If the stop and target are both touched on one candle, the stop is assumed first.\n"
            "- Drawdown is shown in cumulative R per closed trade, not as a portfolio equity curve. Trades across symbols can overlap. Adjust round-trip friction to reflect your own costs."
        )

    with st.spinner("Simulating historical setups and exits…"):
        trades = build_backtest(
            frames, ma_type, slope_days, support_pct, max_distance_pct,
            exit_policy, target_r, max_holding, friction_bps,
        )

    if trades.empty:
        st.info("No completed trades matched these rules in the selected data period.")
    else:
        summary = summarize_trades(trades)
        m1, m2, m3 = st.columns(3)
        m1.metric("Closed trades", summary["Trades"])
        m2.metric("Win rate", f"{summary['Win rate / %']:.1f}%")
        m3.metric("Average result", f"{summary['Avg result / R']:.2f} R")
        m4, m5, m6 = st.columns(3)
        m4.metric("Profit factor", "∞" if summary["Profit factor"] == float("inf") else f"{summary['Profit factor']:.2f}")
        m5.metric("Maximum drawdown", f"{summary['Max drawdown / R']:.2f} R")
        m6.metric("Average net return", f"{summary['Avg net return / %']:.2f}%")

        equity = trades[["Exit date", "Net result / R"]].copy()
        equity["Trade"] = range(1, len(equity) + 1)
        equity["Cumulative R"] = equity["Net result / R"].cumsum()
        st.markdown("**Closed-trade cumulative result (R)**")
        st.line_chart(equity.set_index("Trade")[["Cumulative R"]], width="stretch")

        by_stock_rows = []
        for symbol, group in trades.groupby("Symbol", sort=True):
            by_stock_rows.append({"Symbol": symbol, **summarize_trades(group)})
        by_stock = pd.DataFrame(by_stock_rows).sort_values("Net result / R", ascending=False)
        by_year_rows = []
        for year, group in trades.groupby("Exit year", sort=True):
            by_year_rows.append({"Exit year": year, **summarize_trades(group)})
        by_year = pd.DataFrame(by_year_rows)

        result_tab, stock_tab, period_tab = st.tabs(["Trades", "By stock", "By exit year"])
        with result_tab:
            st.dataframe(trades.drop(columns=["Exit year"]), hide_index=True, width="stretch")
            st.download_button("Download backtest trades as CSV", trades.to_csv(index=False), "44ma_backtest.csv", "text/csv")
        with stock_tab:
            st.dataframe(by_stock, hide_index=True, width="stretch")
        with period_tab:
            st.dataframe(by_year, hide_index=True, width="stretch")

st.divider()
st.caption("Screening and historical simulation only. No orders are placed. Backtest results depend on the selected rules and daily-candle assumptions and do not predict future returns. Yahoo Finance data is an unofficial source; verify prices with your broker.")

