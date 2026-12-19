"""Streamlit page for the parabolic short scanner and portfolio simulation."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from io import StringIO
from zoneinfo import ZoneInfo
import math
import re

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")


def fetch_csv(url):
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    return pd.read_csv(StringIO(response.text), skipinitialspace=True)


@st.cache_data(ttl=3600, show_spinner=False)
def band_report(day):
    stamp = day.strftime("%d%m%Y")
    bands = fetch_csv(f"https://nsearchives.nseindia.com/content/equities/sec_list_{stamp}.csv")
    bands.columns = bands.columns.str.strip()
    band_col = next((c for c in bands if "band" in c.lower()), None)
    if not band_col or "Symbol" not in bands or "Series" not in bands:
        raise ValueError("NSE price-band report format changed.")
    bands = bands[bands["Series"].astype(str).str.strip() == "EQ"].copy()
    bands["Band"] = pd.to_numeric(bands[band_col], errors="coerce")
    return bands.set_index(bands["Symbol"].astype(str).str.strip())["Band"].to_dict()


@st.cache_data(ttl=3600, show_spinner=False)
def report(day):
    stamp = day.strftime("%d%m%Y")
    daily = fetch_csv(f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{stamp}.csv")
    daily.columns = daily.columns.str.strip().str.upper()
    band_map = band_report(day)
    daily = daily[daily["SERIES"].astype(str).str.strip() == "EQ"].copy()
    for c in ("PREV_CLOSE", "HIGH_PRICE", "TTL_TRD_QNT"):
        daily[c] = pd.to_numeric(daily[c], errors="coerce")
    daily["SYMBOL"] = daily["SYMBOL"].astype(str).str.strip()
    daily["Band"] = daily["SYMBOL"].map(band_map)
    return daily[["SYMBOL", "PREV_CLOSE", "HIGH_PRICE", "TTL_TRD_QNT", "Band"]]


def pattern(prices):
    if len(prices) < 5:
        return None
    a = next((i for i in range(1, min(4, len(prices)-2))
              if prices[i] > prices[i-1] and prices[i] >= prices[i+1]
              and prices[i] / prices[0] >= 1.03), None)
    if a is None:
        return None
    dip = next((i for i in range(a+1, len(prices)-1) if prices[i] <= prices[a]*.99), None)
    if dip is None:
        return None
    b = max((i for i in range(dip+1, len(prices)) if prices[i] > prices[a]), default=-1)
    if b < 0 or b < len(prices)-2:
        return None
    last = prices[-1]
    step = 5 if last < 100 else 10 if last < 500 else 50 if last < 1000 else 100
    return round(math.ceil((max(prices[b:])+.01)/step)*step-.30, 2)


@st.cache_data(ttl=900, show_spinner=False)
def yahoo_history(symbol):
    ticker = yf.Ticker(f"{symbol}.NS")
    candles = ticker.history(period="1mo", interval="5m", auto_adjust=False, raise_errors=True)
    if candles.empty:
        raise ValueError("No intraday candles")
    if candles.index.tz is None:
        candles.index = candles.index.tz_localize(IST)
    else:
        candles.index = candles.index.tz_convert(IST)
    try:
        shares = ticker.get_shares_full(start=(datetime.now(IST)-timedelta(days=400)).date().isoformat())
        if shares is not None and not shares.empty:
            shares.index = pd.to_datetime(shares.index, utc=True).tz_convert(IST)
        else:
            shares = pd.Series(dtype=float)
    except Exception:
        shares = pd.Series(dtype=float)
    return candles.dropna(subset=["Open", "High", "Low", "Close"]), shares


@st.cache_data(ttl=120, show_spinner=False)
def gainers_feed():
    response = requests.get("https://www.nseindia.com/api/live-analysis-variations?index=gainers", timeout=15)
    response.raise_for_status()
    return response.json()["allSec"]


def scan_latest(move, cap, cleared):
    feed = gainers_feed()
    stamp = datetime.strptime(feed["timestamp"], "%d-%b-%Y %H:%M:%S").replace(tzinfo=IST)
    bands = band_report(stamp)
    rows = []
    for item in feed["data"][:20]:
        symbol = item.get("symbol", "")
        if (not re.fullmatch(r"[A-Z0-9&-]+", symbol) or item.get("series") != "EQ"
                or bands.get(symbol) != 20 or float(item.get("perChange", 0)) < move
                or cleared.get((stamp.date().isoformat(), symbol)) == "event"):
            continue
        try:
            candles, shares = yahoo_history(symbol)
            prior = shares[(shares.index.date < stamp.date()) & (shares > 0)] if not shares.empty else shares
            bars = candles[candles.index.date == stamp.date()].copy()
            bars["minute"] = bars.index.hour*60 + bars.index.minute
            end_minute = stamp.hour*60 + stamp.minute
            bars = bars[(bars.minute >= 555) & (bars.minute+5 <= end_minute)]
            if prior.empty or bars.empty or bars.Volume.sum() < 100000:
                continue
            price = float(bars.Close.iloc[-1])
            market_cap = float(prior.iloc[-1])*price/1e7
            if market_cap < cap:
                continue
            points = []
            for end in range(565, min(end_minute, 900)+1, 10):
                pair = bars[(bars.minute >= end-10) & (bars.minute < end)]
                if len(pair) == 2 and list(pair.minute) == [end-10, end-5]:
                    points.append(float(pair.Close.iloc[-1]))
            entry = pattern(points)
            if entry is None or entry <= price:
                continue
            rows.append({"Symbol": symbol, "Last price (₹)": price, "Rise (%)": item["perChange"],
                         "Cap (₹Cr, estimated)": round(market_cap, 1), "Limit sell (₹)": entry,
                         "Stop (₹)": round(entry*1.015, 2), "News": cleared.get((stamp.date().isoformat(), symbol), "unverified")})
        except Exception:
            continue
    return stamp, pd.DataFrame(rows)


def simulate_day(day, rows, histories, move, cap, target_r, cleared, include_unknown, costs):
    candidates = []
    snapshots = []
    for _, row in rows.iterrows():
        symbol = row["SYMBOL"]
        if symbol not in histories:
            continue
        candles, shares = histories[symbol]
        bars = candles[candles.index.date == day.date()].copy()
        if bars.empty:
            continue
        prior_shares = shares[(shares.index.date < day.date()) & (shares > 0)] if not shares.empty else shares
        bars["minute"] = bars.index.hour*60+bars.index.minute
        bars = bars[(bars.minute >= 555) & (bars.minute < 930)]
        share_count = float(prior_shares.iloc[-1]) if not prior_shares.empty else 0
        snapshots.append((symbol, bars, float(row["PREV_CLOSE"]), share_count, row["Band"]))
    attempted = set()
    points = {s: [] for s, *_ in snapshots}
    volumes = {s: 0 for s, *_ in snapshots}
    for end in range(565, 901, 10):
        ranked = []
        for symbol, bars, prev, shares, band in snapshots:
            pair = bars[(bars.minute >= end-10) & (bars.minute < end)]
            if len(pair) != 2 or list(pair.minute) != [end-10, end-5]:
                continue
            price = float(pair.Close.iloc[-1])
            points[symbol].append(price)
            volumes[symbol] += float(pair.Volume.sum())
            change = (price/prev-1)*100
            if change >= move:
                ranked.append((change, symbol, price, bars, prev, shares, band))
        if end < 660 or end >= 900:
            continue
        ranked.sort(key=lambda x: (-x[0], x[1]))
        for _, symbol, price, bars, prev, shares, band in ranked[:20]:
            if symbol in attempted or band != 20 or volumes[symbol] < 100000 or shares*price/1e7 < cap:
                continue
            state = cleared.get((day.date().isoformat(), symbol), "unverified")
            if state == "event" or (state == "unverified" and not include_unknown):
                continue
            entry_level = pattern(points[symbol])
            if entry_level is None or entry_level <= price or entry_level > prev*1.2:
                continue
            attempted.add(symbol)
            entry = stop = target = exit_price = None
            entry_minute = exit_minute = None
            reason = ""
            for _, bar in bars[bars.minute >= end].iterrows():
                minute = int(bar.minute)
                if entry is None:
                    if minute >= 900:
                        break
                    if bar.High < entry_level:
                        continue
                    entry = max(entry_level, float(bar.Open))
                    entry_minute = minute
                    stop = entry*1.015
                    target = entry-(stop-entry)*target_r
                    active_stop = stop
                    if bar.High >= stop:
                        exit_price, exit_minute, reason = stop, minute, "Initial stop"
                        break
                    continue
                if minute >= 920:
                    exit_price, exit_minute, reason = float(bar.Open), minute, "15:20 exit"
                    break
                if bar.High >= active_stop:
                    exit_price, exit_minute = max(active_stop, float(bar.Open)), minute
                    reason = "Break-even stop" if active_stop == entry else "Initial stop"
                    break
                if bar.Low <= target:
                    exit_price, exit_minute, reason = target, minute, "Target"
                    break
                if bar.Low <= entry*.985:
                    active_stop = entry
            if exit_price is not None:
                candidates.append(dict(date=day.date().isoformat(), symbol=symbol, entry=entry,
                    exit=exit_price, entry_minute=entry_minute, exit_minute=exit_minute,
                    reason=reason, news=state, stop=stop, target=target))
    return candidates


def portfolio(candidates, initial, costs):
    equity = float(initial)
    reserved = 0.
    peak = equity
    drawdown = 0.
    open_trades, closed = [], []
    curve = [equity]
    day, entries = None, 0

    def settle(date, minute, flush=False):
        nonlocal equity, reserved, peak, drawdown
        open_trades.sort(key=lambda t: (t["date"], t["exit_minute"], t["symbol"]))
        while open_trades and (flush or (open_trades[0]["date"], open_trades[0]["exit_minute"]) < (date, minute)):
            t = open_trades.pop(0)
            reserved -= t["capital_used"]
            equity += t["pnl"]
            t["capital_after"] = equity
            closed.append(t)
            peak = max(peak, equity)
            drawdown = max(drawdown, (peak-equity)/peak*100)
            curve.append(equity)

    for t in sorted(candidates, key=lambda t: (t["date"], t["entry_minute"], t["symbol"])):
        settle(t["date"], t["entry_minute"])
        if t["date"] != day:
            day, entries = t["date"], 0
        if entries >= 2:
            continue
        per_share_risk = t["entry"]*(.015+costs/10000)
        qty = math.floor(min(equity*.01/per_share_risk, max(0, equity-reserved)/t["entry"]))
        if qty < 1:
            continue
        used = qty*t["entry"]
        pnl = qty*(t["entry"]-t["exit"]-t["entry"]*costs/10000)
        open_trades.append({**t, "quantity": qty, "capital_used": used, "pnl": pnl})
        reserved += used
        entries += 1
    settle("", 0, True)
    return pd.DataFrame(closed), equity, drawdown, curve


st.title("Parabolic Short Scanner")
st.caption("Yahoo Finance 5-minute candles · NSE dated reports · simulated trades only")
st.info("Intraday Yahoo history is limited. This page replays recent completed sessions. "
        "NSE reports and historical share counts are required for strict filters. "
        "News clearance is manual. No orders are placed.")
with st.sidebar:
    st.subheader("Backtest settings")
    sessions = st.selectbox("Completed sessions", [5, 10, 15])
    move = st.selectbox("Minimum rise (%)", [10, 15])
    cap = st.selectbox("Minimum market cap (₹ crore)", [700, 500])
    capital = st.number_input("Initial capital (₹)", min_value=1000, value=100000, step=1000)
    costs = st.number_input("Round-trip costs (bps)", min_value=0, max_value=500, value=10)
    events = st.text_area("News checks (date,symbol,clear/event)", placeholder="2026-12-18,RELIANCE,clear")
    unknown = st.checkbox("Include unverified news in simulation", value=True)
cleared = {}
for line in events.splitlines():
    parts = [p.strip() for p in line.split(",")]
    if len(parts) == 3 and parts[2].lower() in ("clear", "event"):
        cleared[(parts[0], parts[1].upper())] = parts[2].lower()

st.subheader("Latest top-gainer scan")
if st.button("Scan latest session"):
    with st.spinner("Checking top gainers, price bands and Yahoo candles…"):
        try:
            stamp, matches = scan_latest(move, cap, cleared)
            now = datetime.now(IST)
            st.caption(f"NSE feed timestamp {stamp:%d %b %Y %H:%M} IST. Yahoo candles may be delayed.")
            if stamp.date() != now.date() or not (660 <= now.hour*60+now.minute < 900):
                st.info("Outside the entry window or feed is from an earlier session. Review only.")
            if matches.empty:
                st.info("No verified technical matches in the latest available feed.")
            else:
                st.dataframe(matches, hide_index=True, width="stretch")
                st.caption("News marked unverified needs manual review before any decision.")
        except Exception:
            st.error("The NSE feed or dated price-band report is unavailable. The strict scan cannot run.")

st.divider()
st.subheader("Portfolio backtest")
if st.button("Run 1:2 and 1:3 backtests", type="primary"):
    with st.spinner("Loading dated NSE reports and real Yahoo candles…"):
        reports = []
        today = datetime.now(IST).date()
        for offset in range(1, 36):
            day = datetime.combine(today-timedelta(days=offset), datetime.min.time(), tzinfo=IST)
            if day.weekday() >= 5:
                continue
            try:
                rows = report(day)
                rows = rows[(rows.PREV_CLOSE > 0) & (rows.HIGH_PRICE >= rows.PREV_CLOSE*(1+move/100))]
                reports.append((day, rows))
                if len(reports) >= sessions:
                    break
            except Exception:
                continue
        if not reports:
            st.error("NSE dated reports could not be loaded. The strict circuit-band filter cannot be verified. Try again later.")
            st.stop()
        reports.reverse()
        symbols = sorted(set(s for _, rows in reports for s in rows.SYMBOL
                             if re.fullmatch(r"[A-Z0-9&-]+", s)))
        if len(symbols) > 300:
            st.error("Too many symbols. Select fewer sessions.")
            st.stop()
        def load(symbol):
            try:
                return symbol, yahoo_history(symbol)
            except Exception:
                return symbol, None
        with ThreadPoolExecutor(max_workers=4) as pool:
            histories = {s: h for s, h in pool.map(load, symbols) if h is not None}
        if not histories:
            st.error("Yahoo intraday candles are unavailable. Try again later.")
            st.stop()
        st.caption(f"{len(reports)} sessions · {len(histories)}/{len(symbols)} Yahoo histories loaded. "
                   "Symbols without historical share counts are excluded.")
        tabs = st.tabs(["1:2 RR", "1:3 RR"])
        for rr, tab in zip((2, 3), tabs):
            with tab:
                candidates = []
                for day, rows in reports:
                    candidates.extend(simulate_day(day, rows, histories, move, cap, rr, cleared, unknown, costs))
                trades, ending, dd, curve = portfolio(candidates, capital, costs)
                n = len(trades)
                wins = int((trades.pnl > 0).sum()) if n else 0
                losses = int((trades.pnl < 0).sum()) if n else 0
                hits = int((trades.reason == "Target").sum()) if n else 0
                a,b,c,d = st.columns(4)
                a.metric("Total trades", n)
                b.metric("Profitable", wins)
                c.metric("Losing", losses)
                d.metric("Break-even", n-wins-losses)
                a,b,c = st.columns(3)
                a.metric("Ending capital", f"₹{ending:,.2f}")
                b.metric("Capital growth", f"{(ending/capital-1)*100:.2f}%")
                c.metric("Target accuracy", f"{hits/n*100:.1f}%" if n else "—")
                st.caption(f"Risk 1% of equity, maximum 2 entries per day. Closed-equity drawdown {dd:.2f}%.")
                st.line_chart(pd.DataFrame({"Capital (₹)": curve}))
                if n:
                    st.dataframe(trades, hide_index=True, width="stretch")
                    st.download_button(f"Download {rr}R trades", trades.to_csv(index=False),
                                       f"parabolic_{rr}R.csv", "text/csv", key=f"download{rr}")
                else:
                    st.info("No completed trades passed the filters.")
st.caption("The ABC pattern is a numerical approximation. Intrabar order is unknown; "
           "stops take precedence when both stop and target are touched. "
           "Yahoo data can be delayed or incomplete. Historical results do not predict future returns.")

