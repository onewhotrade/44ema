# 44 MA Scanner

A daily-candle watchlist scanner for the 44 moving-average pullback rules. Select the current F&O stock universe, the current Nifty 100 constituents, or a custom list. It displays rule matches and chart links; it does not trade.

The **Backtest** view simulates the same setup filters over the selected daily-price history. It reports completed trades, win rate, average result in R, profit factor, closed-trade drawdown in R, average return, and breakdowns by stock and exit year. The exit rule can be either the setup low plus a close below the 44 MA, or the setup low plus a fixed R target.

## Run it

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Publish it for access from anywhere

1. Put these files in a GitHub repository.
2. Create a Streamlit Community Cloud app and select the repository, branch, and `app.py`.
3. Open the generated app URL on any device. Keep the repository public if using the free Community Cloud plan; do not put credentials in the source files.

The app uses daily Yahoo Finance candles through `yfinance`. This is an unofficial Yahoo data interface, so validate prices and dates with your broker. Universe constituents refresh daily from the official Nifty Indices Nifty 100 CSV and the public FYERS NSE F&O symbol master; no FYERS account or credentials are used for this list. Price candles cache for 15 minutes and are intended for after-close swing screening, not intraday decisions or a live feed.

## Rule interpretation

- 44-period SMA or EMA (selectable).
- The latest candle closes green and above the average.
- Its low is within the selected support tolerance around the average.
- The average slopes upward across the selected lookback.
- The close has not exceeded the selected extension limit above the average.
- The setup candle high is shown as a reference trigger; the scanner does not submit orders.

Tune the tolerances to match the exact rules you intend to follow. The source video summary does not specify numeric definitions for “clearly sloping,” “touching support,” or “late.”

## Backtest assumptions

- A setup candle is evaluated after its daily close. A breakout entry can occur only in the next session, at the setup high or the next-session open when it gaps above the trigger.
- The initial stop is the setup candle low. Exits follow the selected rule or the maximum holding period.
- Since daily OHLC candles do not reveal which level traded first, the simulation assumes the stop is hit first if stop and target are both touched on one candle.
- Drawdown is measured in cumulative R across closed trades. Trades across symbols may overlap, so this is not a portfolio equity curve.
- Round-trip friction is optional and defaults to zero; enter your own estimated slippage and costs.
- Historical results are a simulation, not a prediction. They do not model intraday sequencing, liquidity, corporate events, or portfolio sizing.

## FYERS data option

To use authenticated FYERS candles instead of Yahoo later, the app will need a server-side connector. Do not paste API secrets or access tokens into this chat or commit them to GitHub. Store them as deployment secrets and complete FYERS' OAuth flow. The official FYERS History API provides candle data: https://fyers.in/api-docs/v3/api/market-data/historical-data/

