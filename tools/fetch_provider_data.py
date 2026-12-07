"""Fetch the two index series from both providers, as CSV, for comparison.

The study's prices were cached from Yahoo Finance with a period argument and
no dates were saved alongside them, so this script re-fetches from Yahoo to
recover the trading dates and fetches the same two indices from Stooq, an
independent provider, so the two can be compared day by day.

Writes plain CSV into the directory given as the first argument, which should
be empty. Nothing is interpreted here; the comparison is done separately by
tools/provider_agreement.py.

    python tools/fetch_provider_data.py provider_check/raw
"""
from __future__ import annotations

import os
import sys
import urllib.request

YAHOO = {"SPX": "^GSPC", "SSEC": "000001.SS"}
STOOQ = {"SPX": "^spx", "SSEC": "^shc"}
D1, D2 = "20140101", "20261231"
UA = "curl/8"


def yahoo(name, ticker, out):
    import yfinance as yf
    d = yf.download(ticker, period="15y", interval="1d",
                    progress=False, auto_adjust=False)
    if d is None or d.empty:
        raise SystemExit(f"yahoo returned nothing for {ticker}")
    d = d.dropna(subset=[("High", ticker)] if isinstance(d.columns[0], tuple)
                 else ["High"])
    path = os.path.join(out, f"yahoo_{name}.csv")
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write("Date,High,Low,Close\n")
        hi = d["High"].values.ravel()
        lo = d["Low"].values.ravel()
        cl = d["Close"].values.ravel()
        for i, ts in enumerate(d.index):
            fh.write(f"{ts.date().isoformat()},{hi[i]:.6f},{lo[i]:.6f},"
                     f"{cl[i]:.6f}\n")
    print(f"  wrote {os.path.basename(path)}: {len(d)} rows, "
          f"{d.index[0].date()} to {d.index[-1].date()}")


def grab(url, path):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=90) as r:
        body = r.read().decode("utf-8", "replace")
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(body)
    n = max(0, len(body.strip().splitlines()) - 1)
    print(f"  wrote {os.path.basename(path)}: {n} rows")
    if n < 100:
        print(f"    WARNING: too few rows; first 200 chars: {body[:200]!r}")
    return n


def cboe(out):
    """The exchange that lists S&P 500 options publishes its own daily
    history of the index. It carries the closing level only, not the high
    and low, which is why it can check one series and not the other."""
    grab("https://cdn.cboe.com/api/global/us_indices/daily_prices/"
         "SPX_History.csv", os.path.join(out, "cboe_SPX.csv"))


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    out = os.path.abspath(sys.argv[1])
    os.makedirs(out, exist_ok=True)
    if os.listdir(out):
        raise SystemExit(f"{out} is not empty; downloads need their own "
                         f"empty directory")
    print("yahoo:")
    for name, t in YAHOO.items():
        yahoo(name, t, out)
    print("cboe:")
    cboe(out)
    print(f"\nwrote into {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
