#! /usr/bin/env python

from datetime import UTC, datetime

from pyahoo import YahooFinance

TICKER = "AAPL"
# url will be https://query1.finance.yahoo.com/v8/finance/chart/AAPL

params = {
    "lang": "en-US",
    "region": "US",
    "interval": "1m",
    "includePrePost": "true",
    "includeAdjustedClose": "true",
    "period1": 1796981400,
    "period2": 1797067800,
}

data = {
    "chart": {
        "result": [
            {
                "meta": {
                    "currency": "USD",
                    "symbol": "AAPL",
                    "exchangeName": "NMS",
                    "isCMEFuture": False,
                    "fullExchangeName": "NasdaqGS",
                    "instrumentType": "EQUITY",
                    "firstTradeDate": 345479400,
                    "regularMarketTime": 1797022801,
                    "hasPrePostMarketData": True,
                    "gmtoffset": -18000,
                    "timezone": "EST",
                    "exchangeTimezoneName": "America/New_York",
                    "regularMarketPrice": 338.65,
                    "regularMarketChangePercent": -0.814,
                    "fulldayPrice": 338.65,
                    "fulldayChange": -1.969,
                    "fulldayChangePercent": -0.577,
                    "fiftyTwoWeekHigh": 360.83,
                    "fiftyTwoWeekLow": 243.42,
                    "regularMarketDayHigh": 342.353,
                    "regularMarketDayLow": 338.17,
                    "regularMarketVolume": 41328814,
                    "longName": "Apple Inc.",
                    "shortName": "Apple Inc.",
                    "chartPreviousClose": 341.43,
                    "previousClose": 341.43,
                    "scale": 3,
                    "priceHint": 2,
                    "currentTradingPeriod": {
                        "pre": {
                            "timezone": "EST",
                            "end": 1796999400,
                            "start": 1796979600,
                            "gmtoffset": -18000,
                        },
                        "regular": {
                            "timezone": "EST",
                            "end": 1797022800,
                            "start": 1796999400,
                            "gmtoffset": -18000,
                        },
                        "post": {
                            "timezone": "EST",
                            "end": 1797037200,
                            "start": 1797022800,
                            "gmtoffset": -18000,
                        },
                    },
                    "tradingPeriods": {
                        "pre": [
                            [
                                {
                                    "timezone": "EST",
                                    "end": 1796999400,
                                    "start": 1796979600,
                                    "gmtoffset": -18000,
                                },
                            ],
                        ],
                        "post": [
                            [
                                {
                                    "timezone": "EST",
                                    "end": 1797037200,
                                    "start": 1797022800,
                                    "gmtoffset": -18000,
                                },
                            ],
                        ],
                        "regular": [
                            [
                                {
                                    "timezone": "EST",
                                    "end": 1797022800,
                                    "start": 1796999400,
                                    "gmtoffset": -18000,
                                },
                            ],
                        ],
                    },
                    "dataGranularity": "1m",
                    "range": "",
                    "validRanges": [
                        "1d",
                        "5d",
                        "1mo",
                        "3mo",
                        "6mo",
                        "1y",
                        "2y",
                        "5y",
                        "10y",
                        "ytd",
                        "max",
                    ],
                },
            },
        ],
    },
}
ctp = {
    "currentTradingPeriod": {
        "pre": {
            "timezone": "EST",
            "end": 1796999400,
            "start": 1796979600,
            "gmtoffset": -18000,
        },
        "regular": {
            "timezone": "EST",
            "end": 1797022800,
            "start": 1796999400,
            "gmtoffset": -18000,
        },
        "post": {
            "timezone": "EST",
            "end": 1797037200,
            "start": 1797022800,
            "gmtoffset": -18000,
        },
    },
}


def main(ticker: str = TICKER) -> None:
    with YahooFinance() as yf:

        # set t1 to 30 minutes before market opens
        t1 = int(datetime(2026, 12, 10, 20, 30, 0, tzinfo=UTC).timestamp())
        t1 += 5 * 60 * 60  # adjust start for time difference (5 hours)
        t2 = t1 + 24 * 60 * 60  # set t2 to 24h after t1, i.e. 30 mins after market closes

        chart = yf.chart(ticker, period1=t1, period2=t2, interval="1m", include_pre_post=True)

        td0 = datetime.fromtimestamp(chart.bars[0].timestamp, tz=UTC)
        td1 = datetime.fromtimestamp(chart.bars[-1].timestamp, tz=UTC)

        print(f"{ticker}: {len(chart)} datapoints received.")
        print(
            f"Data received for"
            f" {td0.strftime('UTC %Y/%m/%d %H:%M:%S')} to"
            f" {td1.strftime('UTC %H:%M:%S')}",
        )
        print(f"Hours received: {(td1 - td0).total_seconds() / 60 / 60}")


def _fmt(t: int) -> datetime:
    return datetime.fromtimestamp(t, tz=UTC)


typical_output = """
AAPL: 735 datapoints received.
Data received for UTC 2026/12/11 01:30:00 to UTC 16:59:33
Hours received: 15.4925
"""


if __name__ == "__main__":
    main()

    for period in ["pre", "regular", "post"]:
        t = ctp["currentTradingPeriod"][period]["start"]
        assert isinstance(t, int)
        assert 1796979600 <= t <= 1797022800
        print(_fmt(t))

    print(_fmt(1797037200))
