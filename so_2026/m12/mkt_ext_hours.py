#! /usr/bin/env python

from datetime import datetime

from pyahoo import YahooFinance

TICKER = "AAPL"


def main(ticker: str = TICKER) -> None:
    with YahooFinance() as yf:

        # set t1 to 30 minutes before market opens
        t1 = int(datetime(2026, 12, 10, 20, 30, 0).timestamp())
        t1 = t1 + 5 * 60 * 60  # adjust start for time difference (5 hours)
        t2 = t1 + 24 * 60 * 60  # set t2 to 24h after t1, i.e. 30 mins after market closes

        chart = yf.chart(ticker, period1=t1, period2=t2, interval="1m", include_pre_post=True)

        td0 = datetime.fromtimestamp(chart.bars[0].timestamp)
        td1 = datetime.fromtimestamp(chart.bars[-1].timestamp)

        print(f"{ticker}: {len(chart)} datapoints received.")
        print(
            f"Data received for"
            f" {td0.strftime("UTC %Y/%m/%d %H:%M:%S")} to"
            f" {td1.strftime("UTC %H:%M:%S")}"
        )
        print(f"Hours received: {(td1 - td0).total_seconds() / 60 / 60}")


if __name__ == "__main__":
    main()
