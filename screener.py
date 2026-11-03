# Generate watchlist via S&P 400 (midcap)
# Runs weekly on GitHub Actions

import io
import sys

import pandas as pd
import requests
import yfinance as yf


def get_midcap_tickers():
    print("Fetching S&P 400 tickers from Wikipedia...")
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()

    tables = pd.read_html(io.StringIO(response.text))
    df = tables[0]

    tickers = df["Symbol"].tolist()
    tickers = [t.replace(".", "-") for t in tickers]
    print(f"Found {len(tickers)} tickers\n")

    return tickers


def screen_universe(tickers,
                    min_market_cap=2e9,
                    max_market_cap=15e9,
                    min_avg_volume=100e3,
                    max_avg_volume=5e6,
                    max_analyst_count=10):

    results = []
    total = len(tickers)

    print(f"Screening {total} tickers...")
    for i, ticker in enumerate(tickers, 1):
        print(f"  [{i}/{total}] {ticker}", end="\r")
        try:
            info = yf.Ticker(ticker).info

            market_cap = info.get("marketCap") or 0
            avg_volume = info.get("averageVolume") or 0
            analyst_count = info.get("numberOfAnalystOpinions", None)
            name = info.get("shortName", ticker)

            # Market cap filter (always applied)
            if not (min_market_cap <= market_cap <= max_market_cap):
                continue

            # Liquidity floor (always applied)
            if avg_volume < min_avg_volume:
                continue

            # Coverage filter
            if analyst_count is not None:
                # Both analyst count AND volume must pass
                coverage_ok = (analyst_count <= max_analyst_count and
                               avg_volume <= max_avg_volume)
            else:
                # Fallback: volume only
                coverage_ok = avg_volume <= max_avg_volume

            if coverage_ok:
                results.append({
                    "ticker": ticker,
                    "name": name,
                    "market_cap": market_cap,
                    "avg_volume": avg_volume,
                    "analyst_count": analyst_count,
                    "coverage_source": "analyst_count+volume" if analyst_count is not None else "volume"
                })

        except Exception as e:
            print(f"\n  Error fetching {ticker}: {e}")

    df = pd.DataFrame(results)
    print(f"\nDone. {len(df)} tickers passed the screen.\n")
    return df


def show_analyst_distribution(df):
    print("Analyst count distribution:")
    bins = [0, 5, 10, 15, float("inf")]
    labels = ["0-5", "6-10", "11-15", "16+"]
    analyst_df = df[df["analyst_count"].notna()].copy()
    analyst_df["analyst_bucket"] = pd.cut(analyst_df["analyst_count"], bins=bins, labels=labels)
    print(analyst_df["analyst_bucket"].value_counts().sort_index())
    print(f"\n  Missing analyst count (used volume fallback): {df['analyst_count'].isna().sum()}")
    print()


tickers = get_midcap_tickers()
df = screen_universe(tickers)

# Guard: don't overwrite a good watchlist with a bad run
if len(df) < 20:
    print("Too few results, keeping the existing watchlist.")
    sys.exit(1)

show_analyst_distribution(df)
df.to_csv("watchlist.csv", index=False)
print(df.sort_values("analyst_count").to_string())
print("\nWatchlist saved to watchlist.csv")
