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
                   target_r: float, max_holding: int, friction_bps: float,
                   start_date: pd.Timestamp | None = None) -> pd.DataFrame:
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
            if start_date is not None and d.index[entry_idx] < start_date:
                i += 1
                continue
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


def moving_average(values: pd.Series, ma_type: str) -> pd.Series:
    return values.rolling(44).mean() if ma_type == "SMA" else values.ewm(span=44, adjust=False).mean()


def weekly_trend_pass(data: pd.DataFrame, asof_idx: int, ma_type: str, slope_weeks: int) -> bool:
    asof = data.index[asof_idx]
    weekly_close = data["Close"].resample("W-FRI").last()
    weekly_close = weekly_close[weekly_close.index <= asof]
    weekly_ma = moving_average(weekly_close, ma_type).dropna()
    if len(weekly_ma) <= slope_weeks:
        return False
    return bool(weekly_close.loc[weekly_ma.index[-1]] > weekly_ma.iloc[-1]
                and weekly_ma.iloc[-1] > weekly_ma.iloc[-(slope_weeks + 1)])


def find_blast_patterns(data: pd.DataFrame, symbol: str, config: dict) -> tuple[pd.DataFrame, list[dict]]:
    d = data.copy()
    d["MA44"] = moving_average(d["Close"], config["ma_type"])
    d["Slope"] = d["MA44"] / d["MA44"].shift(config["slope_days"]) - 1
    d["Volume"] = d.get("Volume", pd.Series(0.0, index=d.index)).fillna(0)
    d["AvgVolume20"] = d["Volume"].rolling(20, min_periods=20).mean().shift(1)
    d["AvgTurnover20"] = (d["Volume"] * d["Close"]).rolling(20, min_periods=20).mean().shift(1)
    delta = d["Close"].diff()
    avg_gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = -delta.clip(upper=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    d["RSI14"] = (100 - 100 / (1 + avg_gain / avg_loss.replace(0, float("nan")))).fillna(50)

    left, right = config["pivot_left"], config["pivot_right"]
    lows = d["Low"].astype(float).tolist()
    pivot_lows = [
        i for i in range(left, len(d) - right)
        if lows[i] < min(lows[i - left:i]) and lows[i] <= min(lows[i + 1:i + right + 1])
    ]
    patterns = []
    for b2 in pivot_lows:
        if d["MA44"].iloc[b2] <= 0 or pd.isna(d["MA44"].iloc[b2]):
            continue
        ma_gap_pct = (lows[b2] / float(d["MA44"].iloc[b2]) - 1) * 100
        if abs(ma_gap_pct) > config["bottom_ma_band_pct"]:
            continue

        pairs = []
        for b1 in pivot_lows:
            separation = b2 - b1
            if separation < config["min_bottom_gap"] or separation > config["max_bottom_gap"]:
                continue
            bottom_diff = abs(lows[b2] - lows[b1]) / ((lows[b2] + lows[b1]) / 2) * 100
            if bottom_diff > config["bottom_tolerance_pct"]:
                continue
            neckline = float(d["High"].iloc[b1 + 1:b2].max())
            neckline_pct = (neckline / max(lows[b1], lows[b2]) - 1) * 100
            if neckline_pct < config["min_neckline_pct"]:
                continue
            pairs.append((neckline_pct, -separation, b1, neckline))
        if not pairs:
            continue
        neckline_pct, _, b1, neckline = max(pairs)

        confirm_idx = None
        confirm_end = min(len(d), b2 + config["confirm_window"] + 1)
        for k in range(b2, confirm_end):
            bar = d.iloc[k]
            near_second_low = float(bar["Low"]) <= lows[b2] * (1 + config["confirm_tolerance_pct"] / 100)
            if float(bar["Close"]) > float(bar["Open"]) and near_second_low and float(bar["Close"]) > lows[b2]:
                confirm_idx = k
                break
        if confirm_idx is None:
            continue

        ready_idx = max(confirm_idx, b2 + right)
        if ready_idx >= len(d) or ready_idx < config["slope_days"]:
            continue
        if pd.isna(d["MA44"].iloc[ready_idx]) or float(d["Slope"].iloc[ready_idx]) <= 0:
            continue
        if config["weekly_filter"] and not weekly_trend_pass(d, ready_idx, config["ma_type"], config["weekly_slope_weeks"]):
            continue
        if float(d["Close"].iloc[ready_idx]) < config["min_price"]:
            continue
        turnover = d["AvgTurnover20"].iloc[ready_idx]
        if pd.isna(turnover) or float(turnover) < config["min_turnover_cr"] * 10_000_000:
            continue
        if config["exclude_circuit_like"]:
            recent = d.iloc[max(0, ready_idx - 4):ready_idx + 1]
            flat = (recent["High"] - recent["Low"]).abs() <= (recent["Close"].abs() * 0.0001).clip(lower=0.01)
            if int(flat.sum()) >= 2:
                continue

        rsi_divergence = float(d["RSI14"].iloc[b2]) >= float(d["RSI14"].iloc[b1]) + config["rsi_difference"]
        if config["require_rsi_divergence"] and not rsi_divergence:
            continue

        trigger = float(d["High"].iloc[confirm_idx]) if config["entry_mode"] == "Confirmation candle high" else neckline
        # Do not count a breakout that happened before the pivot was confirmed and the setup was knowable.
        if ready_idx > confirm_idx and (d["High"].iloc[confirm_idx + 1:ready_idx + 1] >= trigger).any():
            continue
        patterns.append({
            "Symbol": symbol,
            "bottom1_idx": b1,
            "bottom2_idx": b2,
            "confirm_idx": confirm_idx,
            "ready_idx": ready_idx,
            "trigger": trigger,
            "neckline": neckline,
            "bottom1": lows[b1],
            "bottom2": lows[b2],
            "stop_reference": lows[b2],
            "neckline_pct": neckline_pct,
            "rsi_divergence": rsi_divergence,
            "turnover": float(turnover),
        })
    patterns.sort(key=lambda item: (item["ready_idx"], item["neckline_pct"]), reverse=True)
    return d, patterns


def scan_blast(frames: dict[str, pd.DataFrame], config: dict, volume_multiple: float,
               excluded_symbols: set[str]) -> tuple[pd.DataFrame, int, int]:
    rows = []
    detected = 0
    volume_confirmed = 0
    for symbol, source in frames.items():
        if symbol in excluded_symbols:
            continue
        d, patterns = find_blast_patterns(source, symbol, config)
        if not patterns:
            continue
        last_idx = len(d) - 1
        current = d.iloc[last_idx]
        eligible = [p for p in patterns if 0 <= last_idx - p["ready_idx"] <= config["max_pattern_age"]]
        pattern = next((p for p in eligible if not (d["High"].iloc[p["ready_idx"] + 1:last_idx] >= p["trigger"]).any()), None)
        if pattern is None:
            continue
        detected += 1
        avg_volume = current["AvgVolume20"]
        volume_ratio = float(current["Volume"] / avg_volume) if pd.notna(avg_volume) and avg_volume > 0 else 0.0
        trigger_hit = float(current["High"]) >= pattern["trigger"]
        if trigger_hit and volume_ratio >= volume_multiple:
            status = "Trigger + volume confirmed"
            volume_confirmed += 1
        elif trigger_hit:
            status = "Trigger hit · volume below filter"
        else:
            status = "Waiting for entry trigger"
        stop = pattern["bottom2"] * (1 - config["stop_buffer_pct"] / 100)
        rows.append({
            "Symbol": symbol,
            "Status": status,
            "Second bottom": d.index[pattern["bottom2_idx"]].strftime("%d %b %Y"),
            "Bottom 1 (₹)": pattern["bottom1"],
            "Bottom 2 (₹)": pattern["bottom2"],
            "Neckline (₹)": pattern["neckline"],
            "Entry trigger (₹)": pattern["trigger"],
            "Stop reference (₹)": stop,
            "Latest close (₹)": current["Close"],
            "Volume / 20d avg": volume_ratio,
            "RSI divergence": "Yes" if pattern["rsi_divergence"] else "No",
            "Avg turnover / ₹Cr": pattern["turnover"] / 10_000_000,
            "Setup age / sessions": last_idx - pattern["ready_idx"],
            "Chart": f"https://finance.yahoo.com/quote/{yahoo_symbol(symbol)}/chart/",
        })
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(["Status", "Volume / 20d avg"], ascending=[True, False])
    return result, detected, volume_confirmed


def build_blast_portfolio(frames: dict[str, pd.DataFrame], config: dict, target_r: int,
                          initial_capital: float, risk_pct: float, volume_multiple: float,
                          entry_window: int, max_holding: int, friction_bps: float,
                          excluded_symbols: set[str]) -> dict:
    prepared = {}
    all_dates = set()
    for symbol, source in frames.items():
        if symbol in excluded_symbols:
            continue
        d, patterns = find_blast_patterns(source, symbol, config)
        if len(d) < 60:
            continue
        pivot_lows = [
            i for i in range(config["pivot_left"], len(d) - config["pivot_right"])
            if float(d["Low"].iloc[i]) < float(d["Low"].iloc[i - config["pivot_left"]:i].min())
            and float(d["Low"].iloc[i]) <= float(d["Low"].iloc[i + 1:i + config["pivot_right"] + 1].min())
        ]
        prepared[symbol] = {"data": d, "patterns": patterns, "pivot_lows": pivot_lows,
                            "date_to_idx": {day: i for i, day in enumerate(d.index)}}
        all_dates.update(d.index)

    if not prepared or not all_dates:
        return {"trades": pd.DataFrame(), "equity": pd.DataFrame(), "ending_equity": initial_capital,
                "max_drawdown": 0.0, "max_drawdown_pct": 0.0, "max_open": 0}

    dates = sorted(all_dates)
    states = {symbol: [{**p, "state": "pending"} for p in item["patterns"]]
              for symbol, item in prepared.items()}
    positions: dict[str, dict] = {}
    last_close: dict[str, float] = {}
    cash = float(initial_capital)
    closed = []
    curve = []
    max_open = 0
    stop_buffer = config["stop_buffer_pct"] / 100
    friction = friction_bps / 10_000

    def exit_position(symbol: str, pos: dict, bar: pd.Series, day: pd.Timestamp,
                      idx: int, reason: str, price: float) -> None:
        nonlocal cash
        qty = pos["quantity"]
        costs = pos["entry"] * qty * friction
        gross = (price - pos["entry"]) * qty
        net = gross - costs
        risk_value = (pos["entry"] - pos["initial_stop"]) * qty
        cash += price * qty - costs
        closed.append({
            "Symbol": symbol,
            "Setup ready": pos["setup_ready"].strftime("%Y-%m-%d"),
            "Second bottom": pos["second_bottom"].strftime("%Y-%m-%d"),
            "Entry date": pos["entry_date"].strftime("%Y-%m-%d"),
            "Exit date": day.strftime("%Y-%m-%d"),
            "Entry (₹)": pos["entry"],
            "Entry candle low (₹)": float(bar["Low"]),
            "Initial stop (₹)": pos["initial_stop"],
            "Final stop (₹)": pos["stop"],
            "Target (₹)": pos[f"target{target_r}"],
            "Exit (₹)": price,
            "Quantity": qty,
            "Capital used (₹)": pos["entry"] * qty,
            "Risk budget (₹)": pos["risk_budget"],
            "Actual initial risk (₹)": risk_value,
            "Exit reason": reason,
            "Reached 2R": pos["reached_2r"],
            "Holding sessions": idx - pos["entry_idx"] + 1,
            "Gross P&L (₹)": gross,
            "Costs (₹)": costs,
            "Net P&L (₹)": net,
            "Net result / R": net / risk_value if risk_value else 0.0,
            "Net return / %": net / (pos["entry"] * qty) * 100 if qty else 0.0,
            "Exit year": day.year,
        })

    def check_bar(symbol: str, pos: dict, bar: pd.Series, day: pd.Timestamp,
                  idx: int, is_entry_bar: bool) -> tuple[str | None, float | None]:
        item = prepared[symbol]
        d = item["data"]
        stop = pos["stop"]
        if not is_entry_bar and float(bar["Open"]) <= stop:
            return ("Trailing stop" if pos["stop_is_trailing"] else "Initial stop"), float(bar["Open"])
        if float(bar["Low"]) <= stop:
            return ("Trailing stop" if pos["stop_is_trailing"] else "Initial stop"), stop
        target2 = pos["target2"]
        target = pos[f"target{target_r}"]
        if float(bar["High"]) >= target2:
            pos["reached_2r"] = True
        if float(bar["High"]) >= target:
            return f"{target_r}R target", max(float(bar["Open"]), target) if not is_entry_bar else target
        if target_r == 3 and pos["reached_2r"]:
            eligible_pivots = [p for p in item["pivot_lows"]
                               if pos["entry_idx"] <= p <= idx - config["pivot_right"]]
            if eligible_pivots:
                recent_pivot = eligible_pivots[-1]
                swing_stop = float(d["Low"].iloc[recent_pivot]) * (1 - stop_buffer)
                if swing_stop > pos["stop"] and swing_stop < float(bar["Close"]):
                    pos["stop"] = swing_stop
                    pos["stop_is_trailing"] = True
        if idx - pos["entry_idx"] + 1 >= max_holding:
            return "Time exit", float(bar["Close"])
        return None, None

    for day in dates:
        if day < config.get("backtest_start_date", dates[0]):
            continue
        exited_today = set()
        for symbol, pos in list(positions.items()):
            item = prepared[symbol]
            idx = item["date_to_idx"].get(day)
            if idx is None:
                continue
            bar = item["data"].iloc[idx]
            last_close[symbol] = float(bar["Close"])
            reason, price = check_bar(symbol, pos, bar, day, idx, False)
            if reason:
                exit_position(symbol, pos, bar, day, idx, reason, float(price))
                del positions[symbol]
                exited_today.add(symbol)

        candidates = []
        for symbol, item in prepared.items():
            if symbol in positions or symbol in exited_today:
                continue
            idx = item["date_to_idx"].get(day)
            if idx is None:
                continue
            d = item["data"]
            bar = d.iloc[idx]
            avg_volume = bar["AvgVolume20"]
            volume_ratio = float(bar["Volume"] / avg_volume) if pd.notna(avg_volume) and avg_volume > 0 else 0.0
            eligible_patterns = []
            for pattern in states[symbol]:
                if pattern["state"] != "pending" or idx <= pattern["ready_idx"]:
                    continue
                age = idx - pattern["ready_idx"]
                if age > entry_window:
                    pattern["state"] = "expired"
                elif float(bar["High"]) >= pattern["trigger"]:
                    pattern["state"] = "triggered" if volume_ratio >= volume_multiple else "low_volume"
                    if volume_ratio >= volume_multiple:
                        eligible_patterns.append(pattern)
            if eligible_patterns:
                pattern = max(eligible_patterns, key=lambda p: (p["ready_idx"], p["neckline_pct"]))
                candidates.append({"symbol": symbol, "pattern": pattern, "idx": idx,
                                   "bar": bar, "volume_ratio": volume_ratio})

        candidates.sort(key=lambda c: (-c["volume_ratio"], -c["pattern"]["ready_idx"], c["symbol"]))
        for candidate in candidates:
            symbol, pattern, idx, bar = candidate["symbol"], candidate["pattern"], candidate["idx"], candidate["bar"]
            if symbol in positions or symbol in exited_today:
                continue
            entry = max(float(bar["Open"]), float(pattern["trigger"]))
            initial_stop = float(bar["Low"]) * (1 - stop_buffer)
            per_share_risk = entry - initial_stop
            if per_share_risk <= 0 or cash <= 0:
                continue
            marked_equity = cash + sum(
                p["quantity"] * float(prepared[s]["data"].iloc[prepared[s]["date_to_idx"].get(day, p["entry_idx"])]["Open"])
                for s, p in positions.items()
            )
            risk_budget = marked_equity * risk_pct / 100
            qty_by_risk = int(risk_budget // per_share_risk)
            qty_by_cash = int(cash // entry)
            qty = min(qty_by_risk, qty_by_cash)
            if qty <= 0:
                continue
            cash -= qty * entry
            pos = {
                "entry": entry, "entry_date": day, "entry_idx": idx,
                "initial_stop": initial_stop, "stop": initial_stop, "stop_is_trailing": False,
                "risk_budget": risk_budget, "quantity": qty,
                "target2": entry + 2 * per_share_risk,
                "target3": entry + 3 * per_share_risk,
                "reached_2r": False,
                "setup_ready": prepared[symbol]["data"].index[pattern["ready_idx"]],
                "second_bottom": prepared[symbol]["data"].index[pattern["bottom2_idx"]],
            }
            positions[symbol] = pos
            pattern["state"] = "entered"
            max_open = max(max_open, len(positions))
            reason, price = check_bar(symbol, pos, bar, day, idx, True)
            if reason:
                exit_position(symbol, pos, bar, day, idx, reason, float(price))
                del positions[symbol]
                exited_today.add(symbol)

        market_value = 0.0
        for symbol, pos in positions.items():
            item = prepared[symbol]
            idx = item["date_to_idx"].get(day)
            if idx is not None:
                last_close[symbol] = float(item["data"]["Close"].iloc[idx])
            market_value += pos["quantity"] * last_close.get(symbol, pos["entry"])
        curve.append({"Date": day, "Equity (₹)": cash + market_value})

    for symbol, pos in list(positions.items()):
        d = prepared[symbol]["data"]
        idx = len(d) - 1
        day = d.index[idx]
        bar = d.iloc[idx]
        exit_position(symbol, pos, bar, day, idx, "End of data", float(bar["Close"]))
        del positions[symbol]
    if curve:
        curve[-1]["Equity (₹)"] = cash
    equity = pd.DataFrame(curve)
    if equity.empty:
        equity = pd.DataFrame([{"Date": dates[-1], "Equity (₹)": cash}])
    equity["Peak (₹)"] = equity["Equity (₹)"].cummax().clip(lower=initial_capital)
    equity["Drawdown (₹)"] = equity["Peak (₹)"] - equity["Equity (₹)"]
    equity["Drawdown / %"] = equity["Drawdown (₹)"] / equity["Peak (₹)"] * 100
    trades = pd.DataFrame(closed)
    if not trades.empty:
        trades = trades.sort_values(["Exit date", "Symbol"]).reset_index(drop=True)
    return {
        "trades": trades,
        "equity": equity,
        "ending_equity": cash,
        "max_drawdown": float(equity["Drawdown (₹)"].max()),
        "max_drawdown_pct": float(equity["Drawdown / %"].max()),
        "max_open": max_open,
    }


st.title("44 MA Scanner")
st.caption("Daily swing setups · rule based watchlists · no orders are placed")
view = st.radio("View", ["Scanner", "Backtest"], horizontal=True, label_visibility="collapsed")
with st.sidebar:
    strategy = st.selectbox("Strategy", ["44 MA Pullback", "Blast · Double Bottom"])
    universe = st.selectbox("Stock universe", ["F&O stocks", "Nifty 100", "Custom symbols"])
    custom = st.text_area("Custom symbols (comma separated)", "RELIANCE,HDFCBANK,INFY") if universe == "Custom symbols" else ""
    ma_type = st.selectbox("44-period average", ["SMA", "EMA"], index=1)
    if strategy.startswith("Blast"):
        backtest_duration = st.selectbox("Backtest duration", ["1 week", "1 month", "3 months", "6 months", "1 year", "15 months", "18 months", "2 years"], index=4)
        long_window = backtest_duration in {"1 year", "15 months", "18 months", "2 years"}
        lookback = st.selectbox("Daily history", ["2y", "5y"], index=1 if backtest_duration in {"15 months", "18 months", "2 years"} else (1 if long_window else 0))
    else:
        backtest_duration = None
        lookback = "5y" if view == "Backtest" else st.selectbox("Daily history", ["1y", "2y", "5y"], index=0)
    refresh = st.button("Refresh data", type="primary", width="stretch")
    if strategy.startswith("Blast"):
        slope_days = st.slider("Daily MA slope (sessions)", 3, 15, 5)
        weekly_filter = st.checkbox("Require rising weekly 44 MA", True)
        bottom_tolerance_pct = st.slider("Bottom similarity tolerance (%)", 1.0, 12.0, 5.0, 0.5)
        bottom_ma_band_pct = st.slider("Bottom distance from MA (%)", 1.0, 15.0, 8.0, 0.5)
        min_bottom_gap = st.slider("Minimum gap between bottoms", 5, 40, 10)
        max_bottom_gap = st.slider("Maximum gap between bottoms", 20, 100, 60, 5)
        min_neckline_pct = st.slider("Minimum W height (%)", 2.0, 20.0, 5.0, 0.5)
        confirm_window = st.slider("Confirmation search window", 1, 10, 5)
        confirm_tolerance_pct = st.slider("Confirmation tolerance (%)", 0.5, 8.0, 3.0, 0.5)
        entry_mode = st.selectbox("Entry trigger", ["Confirmation candle high", "W-pattern neckline"])
        volume_multiple = st.slider("Breakout volume / 20-day average", 1.0, 4.0, 1.5, 0.1)
        require_rsi = st.checkbox("Require bullish RSI divergence", False)
        rsi_difference = st.slider("RSI improvement", 0, 20, 3)
        min_price = st.number_input("Minimum price (₹)", 0.0, value=20.0, step=5.0)
        min_turnover_cr = st.number_input("Min average turnover (₹ crore)", 0.0, value=5.0, step=1.0)
        exclude_circuits = st.checkbox("Exclude circuit-like candles", True)
        max_pattern_age = st.slider("Max setup age (sessions)", 1, 20, 10)
        entry_window = st.slider("Entry trigger valid sessions", 1, 10, 5)
        max_holding = st.slider("Max holding sessions", 5, 10, 10)
        stop_buffer_pct = st.number_input("Stop buffer below entry candle low (%)", 0.0, 2.0, 0.1, 0.1)
        initial_capital = st.number_input("Initial capital (₹)", 10000, 10000000, 100000, 10000)
        risk_pct = st.number_input("Risk per trade (%)", 0.1, 5.0, 1.0, 0.1)
        friction_bps = st.number_input("Costs and slippage (bps)", 0.0, 500.0, 0.0, 5.0)
        excluded_text = st.text_input("Exclude event-risk symbols", "")
    else:
        slope_days = st.slider("MA slope lookback (sessions)", 3, 15, 5)
        support_pct = st.slider("Support tolerance (%)", 0.0, 3.0, 1.0, 0.1)
        max_distance_pct = st.slider("Maximum distance above MA (%)", 0.5, 8.0, 3.0, 0.5)
if refresh:
    download_history.clear()
    get_universe.clear()
if universe == "Custom symbols":
    symbols = list(dict.fromkeys(x.strip().upper() for x in custom.split(",") if x.strip()))
else:
    try:
        with st.spinner("Loading stock universe…"):
            symbols = get_universe(universe)
    except Exception as exc:
        st.error(f"Could not load {universe}: {exc}")
        st.stop()
if not symbols:
    st.info("Add stock symbols to start scanning.")
    st.stop()
with st.spinner(f"Loading {lookback} of Yahoo daily candles for {len(symbols)} stocks…"):
    frames = download_history(tuple(symbols), lookback)
if not frames:
    st.error("Yahoo returned no candles. Try refreshing later.")
    st.stop()
latest = max(x.index[-1] for x in frames.values())
if strategy.startswith("Blast"):
    duration_offsets = {"1 week": pd.Timedelta(days=7), "1 month": pd.DateOffset(months=1), "3 months": pd.DateOffset(months=3), "6 months": pd.DateOffset(months=6), "1 year": pd.DateOffset(years=1), "15 months": pd.DateOffset(months=15), "18 months": pd.DateOffset(months=18), "2 years": pd.DateOffset(years=2)}
    backtest_start = latest - duration_offsets[backtest_duration]
    warmup_start = backtest_start - pd.DateOffset(months=15)
    frames = {symbol: frame.loc[frame.index >= warmup_start].copy() for symbol, frame in frames.items()}
st.caption(f"Latest daily candle: {latest:%d %b %Y} · Yahoo Finance · cached 15 minutes")
if strategy.startswith("Blast"):
    config = {"ma_type": ma_type, "slope_days": slope_days, "backtest_start_date": backtest_start, "weekly_filter": weekly_filter, "weekly_slope_weeks": 2, "bottom_tolerance_pct": bottom_tolerance_pct, "bottom_ma_band_pct": bottom_ma_band_pct, "min_bottom_gap": min_bottom_gap, "max_bottom_gap": max_bottom_gap, "min_neckline_pct": min_neckline_pct, "confirm_window": confirm_window, "confirm_tolerance_pct": confirm_tolerance_pct, "entry_mode": entry_mode, "require_rsi_divergence": require_rsi, "rsi_difference": rsi_difference, "min_price": min_price, "min_turnover_cr": min_turnover_cr, "exclude_circuit_like": exclude_circuits, "max_pattern_age": max_pattern_age, "pivot_left": 2, "pivot_right": 2, "stop_buffer_pct": stop_buffer_pct}
    excluded = {x.strip().upper() for x in excluded_text.split(",") if x.strip()}
    if view == "Scanner":
        matches, detected, confirmed = scan_blast(frames, config, volume_multiple, excluded)
        a,b,c = st.columns(3); a.metric("Stocks scanned", len(frames)); b.metric("Current W setups", detected); c.metric("Trigger + volume confirmed", confirmed)
        st.subheader("Blast Strategy candidates")
        st.caption("Daily rising 44 MA + double bottom + selected liquidity, weekly, volume and trigger filters. Manually exclude earnings/news risk stocks; Yahoo does not reliably provide event blackout data.")
        if matches.empty: st.info("No stocks meet all selected filters today.")
        else:
            st.dataframe(matches, hide_index=True, width="stretch", column_config={"Chart": st.column_config.LinkColumn(display_text="Yahoo chart")})
            st.download_button("Download candidates CSV", matches.to_csv(index=False), "blast_candidates.csv", "text/csv")
    else:
        st.subheader("Blast portfolio backtest")
        st.caption("Selected window: **" + backtest_duration + "** (entries from " + backtest_start.strftime("%d %b %Y") + " onward). Earlier candles warm up indicators and identify setups. Risk budget is 1% of current marked equity per entry; quantity is risk budget divided by entry-to-stop distance and capped by available cash. The 2R and 3R tests start independently. No partial profit is booked at 2R. The 3R scenario trails to a confirmed swing low after 2R. Same-day stop/target collisions assume stop first. Earnings/news exclusions are manual.")
        with st.spinner("Simulating separate 2R and 3R portfolios…"):
            result2 = build_blast_portfolio(frames, config, 2, initial_capital, risk_pct, volume_multiple, entry_window, max_holding, friction_bps, excluded)
            result3 = build_blast_portfolio(frames, config, 3, initial_capital, risk_pct, volume_multiple, entry_window, max_holding, friction_bps, excluded)
        for target, result in [(2, result2), (3, result3)]:
            trades = result["trades"]
            st.markdown("### " + str(target) + "R target" + (" with swing trail after 2R" if target == 3 else ""))
            if trades.empty:
                st.info("No completed trades in this scenario.")
                continue
            hits = int((trades["Exit reason"] == f"{target}R target").sum()); wins = int((trades["Net P&L (₹)"] > 0).sum())
            initial_sl = int((trades["Exit reason"] == "Initial stop").sum()); trailing_sl = int((trades["Exit reason"] == "Trailing stop").sum())
            a,b,c,d = st.columns(4); a.metric("Closed trades", len(trades)); b.metric("Win rate", f"{wins/len(trades)*100:.1f}%"); c.metric("Target hits / accuracy", f"{hits} / {hits/len(trades)*100:.1f}%"); d.metric("Initial / trailing SL", f"{initial_sl} / {trailing_sl}")
            a,b,c,d = st.columns(4); a.metric("Net P&L", f"₹{trades['Net P&L (₹)'].sum():,.0f}"); b.metric("Ending capital", f"₹{result['ending_equity']:,.0f}"); c.metric("Max drawdown", f"₹{result['max_drawdown']:,.0f} ({result['max_drawdown_pct']:.1f}%)"); losses = abs(trades.loc[trades['Net P&L (₹)'] < 0, 'Net P&L (₹)'].sum()); gains = trades.loc[trades['Net P&L (₹)'] > 0, 'Net P&L (₹)'].sum(); d.metric("Profit factor", f"{gains/losses:.2f}" if losses else "∞")
            st.write({"Exit reasons": trades["Exit reason"].value_counts().to_dict(), "Average R": round(float(trades["Net result / R"].mean()),2), "Median R": round(float(trades["Net result / R"].median()),2), "Average holding sessions": round(float(trades["Holding sessions"].mean()),1), "Reached 2R": int(trades["Reached 2R"].sum()), "Max simultaneous positions": result["max_open"]})
            tab1, tab2 = st.tabs(["Every trade", "By stock"])
            with tab1:
                st.dataframe(trades.drop(columns=["Exit year"]), hide_index=True, width="stretch")
                st.download_button(f"Download {target}R trades CSV", trades.to_csv(index=False), f"blast_{target}R_trades.csv", "text/csv", key=f"trades{target}")
            with tab2:
                by_stock = trades.groupby("Symbol").agg(Trades=("Symbol","size"), Wins=("Net P&L (₹)",lambda x:int((x>0).sum())), Net_PnL_Rs=("Net P&L (₹)","sum"), Target_hits=("Exit reason",lambda x:int((x==f"{target}R target").sum()))).reset_index().sort_values("Net_PnL_Rs",ascending=False)
                st.dataframe(by_stock, hide_index=True, width="stretch")
else:
    if view == "Scanner":
        matches, eligible = scan(frames, ma_type, slope_days, support_pct, max_distance_pct)
        a,b,c = st.columns(3); a.metric("Stocks scanned",len(symbols)); b.metric("Enough history",eligible); c.metric("Rule matches",len(matches))
        st.subheader("Potential 44 MA pullback setups")
        if matches.empty: st.info("No stocks match the selected rules.")
        else: st.dataframe(matches, hide_index=True, width="stretch")
    else:
        st.subheader("Two year risk-reward comparison")
        backtest_start = latest - pd.DateOffset(years=2)
        st.caption(f"Entries from {backtest_start:%d %b %Y} to {latest:%d %b %Y}. Each target is simulated independently using the selected {ma_type} pullback rules.")
        holding = st.slider("Max holding sessions", 5, 120, 60, 5)
        costs = st.number_input("Round trip costs and slippage (bps)", 0.0, 500.0, 0.0, 5.0)
        results = {}
        with st.spinner("Simulating 2R and 3R targets…"):
            for target in (2, 3):
                results[target] = build_backtest(frames, ma_type, slope_days, support_pct, max_distance_pct,
                                                 "Stop or fixed R target", target, holding, costs, backtest_start)
        comparison = []
        for target, trades in results.items():
            if trades.empty:
                comparison.append({"Risk-reward": f"1:{target}", "Trades": 0, "Target accuracy / %": None, "Win rate / %": None})
                continue
            hits = int((trades["Exit reason"] == f"{target}R target").sum())
            comparison.append({"Risk-reward": f"1:{target}", "Trades": len(trades), "Target hits": hits,
                               "Target accuracy / %": hits / len(trades) * 100,
                               **summarize_trades(trades)})
        st.dataframe(pd.DataFrame(comparison), hide_index=True, width="stretch")
        st.caption("Target accuracy is the share of closed trades that hit the target. Win rate counts all trades with positive net returns. Both include time exits in the denominator.")
        for target, trades in results.items():
            st.markdown(f"### 1:{target} trades")
            if trades.empty:
                st.info("No completed trades in this scenario.")
                continue
            st.line_chart(trades.set_index("Exit date")["Net result / R"].cumsum(), y_label="Cumulative R")
            st.dataframe(trades, hide_index=True, width="stretch")
            st.download_button(f"Download 1:{target} trades", trades.to_csv(index=False),
                               f"44ma_1_to_{target}_trades.csv", "text/csv", key=f"pullback_{target}")
        st.caption("Entry is tested on the next daily candle above the setup high, with the setup low as stop. When both stop and target are touched, the stop is assumed first. Open trades at the end of the data close at the last close. Current universe membership introduces survivorship bias. Results can include overlapping trades and do not model portfolio cash constraints.")
st.divider()
st.caption("Scanner and simulation only. Yahoo Finance is an unofficial source of daily candles. Historical results depend on assumptions and do not predict future returns. Verify prices with your broker.")

