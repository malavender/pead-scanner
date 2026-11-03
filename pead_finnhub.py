# Finnhub PEAD scanner (standalone, for parallel comparison against yfinance version)

import finnhub
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import time
import os

FINNHUB_API_KEY = os.environ["FINNHUB_API_KEY"]

SIGNALS_FILE = "signals_finnhub.csv"
WATCHLIST_FILE = "watchlist.csv"
FETCH_LOG_FILE = "fetch_log_finnhub.csv"

LOOKBACK_DAYS = 5
MAX_ENTRY_AGE_DAYS = 2  # only pull price/volume for events still inside the actionable entry window

MIN_SURPRISE_PCT = 5.0
MIN_PRICE_MOVE = 0.00
MAX_PRICE_MOVE = 0.10
MIN_VOLUME_MULTIPLIER = 1.0

# Finnhub free tier: 60 calls/minute, 30/sec burst cap. Pace conservatively.
CALLS_PER_MINUTE = 55
SECONDS_PER_CALL = 60.0 / CALLS_PER_MINUTE

client = finnhub.Client(api_key=FINNHUB_API_KEY)


def load_watchlist():
    if not os.path.exists(WATCHLIST_FILE):
        print(f"ERROR: {WATCHLIST_FILE} not found.")
        return None
    df = pd.read_csv(WATCHLIST_FILE)
    print(f"Loaded {len(df)} tickers from watchlist.\n")
    return df


def log_fetch(ticker, field, value):
    """Log wall clock fetch time for every meaningful data pull, for lag comparison."""
    row = {
        "ticker": ticker,
        "field": field,
        "value": value,
        "fetch_time": datetime.now().isoformat(),
    }
    df = pd.DataFrame([row])
    header = not os.path.exists(FETCH_LOG_FILE)
    df.to_csv(FETCH_LOG_FILE, mode="a", header=header, index=False)


def get_earnings_calendar(lookback_days):
    """One call covers the whole market for the date range. Returns dict keyed by ticker."""
    today = datetime.now()
    from_date = (today - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    to_date = today.strftime("%Y-%m-%d")

    try:
        result = client.earnings_calendar(_from=from_date, to=to_date, symbol="", international=False)
        time.sleep(SECONDS_PER_CALL)
        events = result.get("earningsCalendar", [])
        by_ticker = {}
        for e in events:
            sym = e.get("symbol")
            if sym and e.get("epsActual") is not None:
                # Keep most recent if duplicate entries appear
                if sym not in by_ticker or e["date"] > by_ticker[sym]["date"]:
                    by_ticker[sym] = e
        return by_ticker
    except Exception as ex:
        print(f"  Error pulling earnings calendar: {ex}")
        return {}


def get_price_data_yfinance(ticker, earnings_date_str, earnings_hour):
    """
    Two-stage lookup. Stage 1 (base_close, reaction_close, reaction_volume, reaction_date)
    is knowable as soon as the reaction day has closed. Stage 2 (next_open, the actual
    entry price) needs one more trading day beyond that and may not exist yet. Splitting
    these means signal eligibility (surprise/price-move/volume) can be evaluated immediately,
    with next_open reported as pending rather than blocking the whole row.
    """
    try:
        earnings_dt = datetime.strptime(earnings_date_str, "%Y-%m-%d")
        start = (earnings_dt - timedelta(days=7)).strftime("%Y-%m-%d")
        end = (earnings_dt + timedelta(days=10)).strftime("%Y-%m-%d")
        hist = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        log_fetch(ticker, "yfinance_price_fetch", "ok" if not hist.empty else "empty")

        if hist.empty:
            return None, None, None, None, None, "no_price_history"

        hist.index = pd.to_datetime(hist.index).normalize()
        earnings_day = pd.Timestamp(earnings_dt.date())

        if earnings_day not in hist.index:
            return None, None, None, None, None, "earnings_day_not_in_history"

        idx = hist.index.get_loc(earnings_day)
        after_close = earnings_hour == "amc"  # Finnhub convention: bmo / amc / dmh

        if after_close:
            # Reaction is next trading day; needs idx+1 to exist for stage 1.
            if idx + 1 >= len(hist):
                return None, None, None, None, None, "reaction_day_not_yet_available"
            base_close = hist["Close"].iloc[idx].item()
            reaction_close = hist["Close"].iloc[idx + 1].item()
            reaction_volume = hist["Volume"].iloc[idx + 1].item()
            reaction_date = hist.index[idx + 1].date()
            next_open = hist["Open"].iloc[idx + 2].item() if idx + 2 < len(hist) else None
        else:
            # Reaction is same day; stage 1 just needs idx to exist, which it does.
            if idx == 0:
                return None, None, None, None, None, "no_prior_trading_day"
            base_close = hist["Close"].iloc[idx - 1].item()
            reaction_close = hist["Close"].iloc[idx].item()
            reaction_volume = hist["Volume"].iloc[idx].item()
            reaction_date = earnings_day.date()
            next_open = hist["Open"].iloc[idx + 1].item() if idx + 1 < len(hist) else None

        log_fetch(ticker, "reaction_close", reaction_close)
        pending_reason = None if next_open is not None else "entry_day_not_yet_available"
        return base_close, reaction_close, reaction_volume, reaction_date, next_open, pending_reason

    except Exception as ex:
        print(f"  Error getting price data for {ticker}: {ex}")
        return None, None, None, None, None, "exception"


def check_signal(surprise_pct, price_move, earnings_volume, avg_volume):
    surprise_ok = surprise_pct >= MIN_SURPRISE_PCT
    price_ok = MIN_PRICE_MOVE <= price_move <= MAX_PRICE_MOVE
    volume_ok = earnings_volume >= avg_volume * MIN_VOLUME_MULTIPLIER
    return surprise_ok and price_ok and volume_ok


SIGNAL_COLUMNS = [
    "ticker", "earnings_date", "earnings_time", "reaction_date",
    "eps_estimate", "eps_reported", "surprise_pct", "base_close",
    "reaction_close", "price_move_pct", "reaction_volume", "avg_volume",
    "volume_ratio", "next_open", "signal", "run_date", "fetch_time",
    "day60_target", "day90_target",
]


def ensure_signals_file():
    """Always leave a signals CSV on disk, even on a run with zero eligible rows."""
    if not os.path.exists(SIGNALS_FILE):
        pd.DataFrame(columns=SIGNAL_COLUMNS).to_csv(SIGNALS_FILE, index=False)


def load_existing_signals():
    if os.path.exists(SIGNALS_FILE):
        return pd.read_csv(SIGNALS_FILE)
    return pd.DataFrame()


def is_duplicate(existing, ticker, earnings_date_str):
    if existing.empty:
        return False
    return ((existing["ticker"] == ticker) &
            (existing["earnings_date"] == earnings_date_str)).any()


def append_signal(row):
    df = load_existing_signals()
    new_row = pd.DataFrame([row])
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(SIGNALS_FILE, index=False)


def run_scanner():
    watchlist = load_watchlist()
    if watchlist is None:
        return

    ensure_signals_file()

    tickers = set(watchlist["ticker"].tolist())
    avg_volumes = dict(zip(watchlist["ticker"], watchlist["avg_volume"]))
    existing_signals = load_existing_signals()

    print(f"Pulling market-wide earnings calendar, last {LOOKBACK_DAYS} day(s)...")
    calendar = get_earnings_calendar(LOOKBACK_DAYS)
    log_fetch("MARKET", "calendar_pull_count", len(calendar))

    relevant = {t: e for t, e in calendar.items() if t in tickers}
    print(f"{len(calendar)} total reporters in window, {len(relevant)} match watchlist.\n")

    signals_found = 0

    skip_reasons = {}

    for i, (ticker, event) in enumerate(relevant.items(), 1):
        print(f"  [{i}/{len(relevant)}] {ticker}", end="\r")

        earnings_date_str = event.get("date")
        eps_estimate = event.get("epsEstimate")
        eps_reported = event.get("epsActual")
        earnings_hour = event.get("hour")  # 'bmo', 'amc', or 'dmh'

        if eps_estimate is None or eps_reported is None or eps_estimate == 0:
            skip_reasons[ticker] = "missing_eps_fields"
            continue

        surprise_pct = ((eps_reported - eps_estimate) / abs(eps_estimate)) * 100
        log_fetch(ticker, "surprise_pct", round(surprise_pct, 2))

        if is_duplicate(existing_signals, ticker, earnings_date_str):
            skip_reasons[ticker] = "duplicate"
            continue

        # Skip the price/volume call entirely if the event is too old to act on.
        # Uses trading days (weekdays), not raw calendar days, so a Friday event
        # reaching into the following Monday/Tuesday isn't wrongly filtered out.
        event_date = datetime.strptime(earnings_date_str, "%Y-%m-%d").date()
        trading_days_elapsed = len(pd.bdate_range(event_date, datetime.today().date())) - 1
        if trading_days_elapsed > MAX_ENTRY_AGE_DAYS:
            skip_reasons[ticker] = f"too_old ({trading_days_elapsed} trading days)"
            continue

        base_close, reaction_close, reaction_volume, reaction_date, next_open, pending_reason = \
            get_price_data_yfinance(ticker, earnings_date_str, earnings_hour)

        if any(v is None for v in [base_close, reaction_close, reaction_volume]):
            skip_reasons[ticker] = pending_reason or "unknown_price_lookup_issue"
            continue

        price_move = (reaction_close - base_close) / base_close
        avg_vol = avg_volumes.get(ticker, 0)
        volume_ratio = reaction_volume / avg_vol if avg_vol > 0 else None

        is_signal = check_signal(surprise_pct, price_move, reaction_volume, avg_vol)

        row = {
            "ticker": ticker,
            "earnings_date": earnings_date_str,
            "earnings_time": earnings_hour,
            "reaction_date": str(reaction_date),
            "eps_estimate": round(eps_estimate, 2),
            "eps_reported": round(eps_reported, 2),
            "surprise_pct": round(surprise_pct, 2),
            "base_close": round(base_close, 2),
            "reaction_close": round(reaction_close, 2),
            "price_move_pct": round(price_move * 100, 2),
            "reaction_volume": int(reaction_volume),
            "avg_volume": int(avg_vol),
            "volume_ratio": round(volume_ratio, 2) if volume_ratio else None,
            "next_open": round(next_open, 2) if next_open is not None else "PENDING",
            "signal": is_signal,
            "run_date": datetime.today().strftime("%Y-%m-%d"),
            "fetch_time": datetime.now().isoformat(),
            "day60_target": (datetime.today() + timedelta(days=60)).strftime("%Y-%m-%d"),
            "day90_target": (datetime.today() + timedelta(days=90)).strftime("%Y-%m-%d"),
        }

        if is_signal:
            append_signal(row)
            signals_found += 1
            entry_note = f"${next_open:.2f}" if next_open is not None else "PENDING (entry day hasn't opened yet)"
            print(f"\n  *** SIGNAL: {ticker}")
            print(f"      Earnings date:    {earnings_date_str} ({earnings_hour})")
            print(f"      Reaction date:    {reaction_date}")
            print(f"      EPS estimate:     {eps_estimate:.2f}")
            print(f"      EPS reported:     {eps_reported:.2f}")
            print(f"      Surprise:         {surprise_pct:.1f}%")
            print(f"      Price move:       {price_move*100:.1f}%")
            print(f"      Volume ratio:     {volume_ratio:.1f}x average" if volume_ratio else "      Volume ratio: N/A")
            print(f"      Base close:       ${base_close:.2f}")
            print(f"      Reaction close:   ${reaction_close:.2f}")
            print(f"      Entry (next open): {entry_note}")
            print(f"      60-day exit:      {row['day60_target']}")
            print(f"      90-day exit:      {row['day90_target']}\n")

    print(f"\nDone. {len(relevant)} earnings event(s) matched, "
          f"{signals_found} signal(s) triggered. "
          f"Signals logged to {SIGNALS_FILE}. Fetch timestamps in {FETCH_LOG_FILE}.")

    if skip_reasons:
        print(f"\n{len(skip_reasons)} matched ticker(s) did not reach {SIGNALS_FILE}:")
        for tkr, reason in skip_reasons.items():
            print(f"  {tkr}: {reason}")


if __name__ == "__main__":
    run_scanner()
