# Main / scanner

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import os

SIGNALS_FILE = "signals.csv"
WATCHLIST_FILE = "watchlist.csv"

LOOKBACK_DAYS = 5

# Signal criteria
MIN_SURPRISE_PCT = 5.0
MIN_PRICE_MOVE = 0.00
MAX_PRICE_MOVE = 0.10
MIN_VOLUME_MULTIPLIER = 1.0


def load_watchlist():
    if not os.path.exists(WATCHLIST_FILE):
        print(f"ERROR: {WATCHLIST_FILE} not found. Run the screener first.")
        return None
    df = pd.read_csv(WATCHLIST_FILE)
    print(f"Loaded {len(df)} tickers from watchlist.\n")
    return df


def trading_day_cutoff(now, lookback_days):
    """
    Trading-day-aware cutoff, not a raw calendar subtraction. A Friday event should
    still be within a 2-trading-day lookback on the following Tuesday, even though
    that's 4 calendar days back, since the market was closed over the weekend.
    """
    bdays = pd.bdate_range(end=now.normalize(), periods=lookback_days + 1)
    return bdays[0]


def get_recent_earnings(ticker, lookback_days):
    """Return most recent past earnings row if within lookback window, else None."""
    try:
        t = yf.Ticker(ticker)
        dates = t.earnings_dates
        if dates is None or dates.empty:
            return None, None

        now = pd.Timestamp.now(tz="America/New_York")
        cutoff = trading_day_cutoff(now, lookback_days)
        past = dates[
            (dates.index < now) &
            (dates.index >= cutoff) &
            (dates["Reported EPS"].notna())
        ]

        if past.empty:
            return None, None

        most_recent = past.iloc[0]
        earnings_date = past.index[0]
        return earnings_date, most_recent

    except Exception as e:
        print(f"  Error getting earnings for {ticker}: {e}")
        return None, None


def is_after_close(earnings_timestamp):
    """Return True if earnings were announced at or after 4PM."""
    return earnings_timestamp.hour >= 16


def get_price_data(ticker, earnings_timestamp):
    """
    Adjust price window based on announcement time:
      - After close (>=4PM): reaction day is day+1, entry is day+2 open
      - Before/during market (<4PM): reaction day is day+0, entry is day+1 open
    """
    try:
        start = (earnings_timestamp - timedelta(days=7)).strftime("%Y-%m-%d")
        end = (earnings_timestamp + timedelta(days=10)).strftime("%Y-%m-%d")
        hist = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)

        if hist.empty:
            return None, None, None, None, None

        hist.index = pd.to_datetime(hist.index).normalize()
        earnings_day = pd.Timestamp(earnings_timestamp.date())

        if earnings_day not in hist.index:
            return None, None, None, None, None

        idx = hist.index.get_loc(earnings_day)

        if is_after_close(earnings_timestamp):
            # Reaction is next trading day
            if idx + 1 >= len(hist):
                return None, None, None, None, None
            base_close = hist["Close"].iloc[idx].item()        # earnings day close (pre-news)
            reaction_close = hist["Close"].iloc[idx + 1].item() # next day close (post-news)
            reaction_volume = hist["Volume"].iloc[idx + 1].item()
            next_open = hist["Open"].iloc[idx + 2].item() if idx + 2 < len(hist) else None  # entry point
            reaction_date = hist.index[idx + 1].date()
        else:
            # Reaction is same day
            if idx == 0:
                return None, None, None, None, None
            base_close = hist["Close"].iloc[idx - 1].item()    # prior day close
            reaction_close = hist["Close"].iloc[idx].item()     # earnings day close
            reaction_volume = hist["Volume"].iloc[idx].item()
            next_open = hist["Open"].iloc[idx + 1].item() if idx + 1 < len(hist) else None
            reaction_date = earnings_day.date()

        return base_close, reaction_close, reaction_volume, next_open, reaction_date

    except Exception as e:
        print(f"  Error getting price data for {ticker}: {e}")
        return None, None, None, None, None


def check_signal(surprise_pct, price_move, earnings_volume, avg_volume):
    surprise_ok = surprise_pct >= MIN_SURPRISE_PCT
    price_ok = MIN_PRICE_MOVE <= price_move <= MAX_PRICE_MOVE
    volume_ok = earnings_volume >= avg_volume * MIN_VOLUME_MULTIPLIER
    return surprise_ok and price_ok and volume_ok


def load_existing_signals():
    if os.path.exists(SIGNALS_FILE):
        return pd.read_csv(SIGNALS_FILE)
    return pd.DataFrame()


def is_duplicate(existing, ticker, earnings_date):
    if existing.empty:
        return False
    return ((existing["ticker"] == ticker) &
            (existing["earnings_date"] == str(earnings_date.date()))).any()


def append_signal(row):
    df = load_existing_signals()
    new_row = pd.DataFrame([row])
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(SIGNALS_FILE, index=False)


def run_scanner():
    watchlist = load_watchlist()
    if watchlist is None:
        return

    tickers = watchlist["ticker"].tolist()
    avg_volumes = dict(zip(watchlist["ticker"], watchlist["avg_volume"]))
    total = len(tickers)
    existing_signals = load_existing_signals()

    print(f"Scanning {total} tickers for earnings in the last {LOOKBACK_DAYS} trading day(s)...")
    print(f"Signal criteria: surprise >= {MIN_SURPRISE_PCT}%, "
          f"price move {MIN_PRICE_MOVE*100:.0f}%-{MAX_PRICE_MOVE*100:.0f}%, "
          f"volume >= {MIN_VOLUME_MULTIPLIER}x average\n")

    signals_found = 0
    earnings_found = 0

    for i, ticker in enumerate(tickers, 1):
        print(f"  [{i}/{total}] {ticker}", end="\r")

        earnings_timestamp, earnings_row = get_recent_earnings(ticker, LOOKBACK_DAYS)
        if earnings_timestamp is None:
            continue

        earnings_found += 1

        surprise_pct = earnings_row.get("Surprise(%)", None)
        eps_estimate = earnings_row.get("EPS Estimate", None)
        eps_reported = earnings_row.get("Reported EPS", None)

        if surprise_pct is None or pd.isna(surprise_pct):
            continue

        after_close = is_after_close(earnings_timestamp)
        base_close, reaction_close, reaction_volume, next_open, reaction_date = \
            get_price_data(ticker, earnings_timestamp)

        if any(v is None for v in [base_close, reaction_close, reaction_volume]):
            continue

        price_move = (reaction_close - base_close) / base_close
        avg_vol = avg_volumes.get(ticker, 0)
        volume_ratio = reaction_volume / avg_vol if avg_vol > 0 else None

        if is_duplicate(existing_signals, ticker, earnings_timestamp):
            continue

        is_signal = check_signal(surprise_pct, price_move, reaction_volume, avg_vol)

        row = {
            "ticker": ticker,
            "earnings_date": str(earnings_timestamp.date()),
            "earnings_time": "after_close" if after_close else "before_close",
            "reaction_date": str(reaction_date),
            "eps_estimate": round(eps_estimate, 2) if eps_estimate else None,
            "eps_reported": round(eps_reported, 2) if eps_reported else None,
            "surprise_pct": round(surprise_pct, 2),
            "base_close": round(base_close, 2),
            "reaction_close": round(reaction_close, 2),
            "price_move_pct": round(price_move * 100, 2),
            "reaction_volume": int(reaction_volume),
            "avg_volume": int(avg_vol),
            "volume_ratio": round(volume_ratio, 2) if volume_ratio else None,
            "next_open": round(next_open, 2) if next_open else None,
            "signal": is_signal,
            "run_date": datetime.today().strftime("%Y-%m-%d"),
            "day60_target": (datetime.today() + timedelta(days=60)).strftime("%Y-%m-%d"),
            "day90_target": (datetime.today() + timedelta(days=90)).strftime("%Y-%m-%d"),
        }

        if is_signal:
            append_signal(row)
            signals_found += 1
            name = watchlist[watchlist["ticker"] == ticker]["name"].values[0]
            print(f"\n  *** SIGNAL: {ticker} ({name})")
            print(f"      Earnings date:    {earnings_timestamp.date()} ({row['earnings_time']})")
            print(f"      Reaction date:    {reaction_date}")
            print(f"      EPS estimate:     {eps_estimate:.2f}")
            print(f"      EPS reported:     {eps_reported:.2f}")
            print(f"      Surprise:         {surprise_pct:.1f}%")
            print(f"      Price move:       {price_move*100:.1f}%")
            print(f"      Volume ratio:     {volume_ratio:.1f}x average")
            print(f"      Base close:       ${base_close:.2f}")
            print(f"      Reaction close:   ${reaction_close:.2f}")
            print(f"      Entry (next open): ${next_open:.2f}" if next_open else "      Entry: N/A")
            print(f"      60-day exit:      {row['day60_target']}")
            print(f"      90-day exit:      {row['day90_target']}\n")

    print(f"\nDone. {earnings_found} earnings event(s) found, "
          f"{signals_found} signal(s) triggered. "
          f"Signals logged to {SIGNALS_FILE}.")


if __name__ == "__main__":
    run_scanner()
