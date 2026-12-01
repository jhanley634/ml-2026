#!/usr/bin/env python

# from https://stackoverflow.com/questions/80019601/match-each-trade-to-latest-quote

from datetime import datetime

import pandas as pd


def main() -> None:
    trades = pd.DataFrame(
        {
            "tradeId": [1, 2, 3, 4, 5],
            "symbol": ["A", "A", "B", "B", "C"],
            "ts": [
                datetime(2026, 11, 1, 9, 30, 2),
                datetime(2026, 11, 1, 9, 30, 5),
                datetime(2026, 11, 1, 9, 30, 1),
                datetime(2026, 11, 1, 9, 30, 5),
                datetime(2026, 11, 1, 9, 30, 5),
            ],
            "tradePrice": [100.1, 100.3, 200.1, 200.4, 300.0],
        }
    )
    quotes = pd.DataFrame(
        {
            "symbol": ["B", "A", "B", "A"],
            "ts": [
                datetime(2026, 11, 1, 9, 30, 4),
                datetime(2026, 11, 1, 9, 30, 3),
                datetime(2026, 11, 1, 9, 30, 2),
                datetime(2026, 11, 1, 9, 30, 0),
            ],
            "bid": [200.2, 100.2, 200.0, 100.0],
        }
    )

    trades = trades.sort_values(["ts", "symbol"]).reset_index(drop=True)
    quotes = quotes.sort_values(["ts", "symbol"]).reset_index(drop=True)

    result = pd.merge_asof(
        trades,
        quotes,
        on="ts",
        by="symbol",
        direction="backward",
        allow_exact_matches=True,
    )
    result = result.rename(columns={"ts_x": "ts", "ts_y": "matched_quote_ts"})
    result = result[["tradeId", "symbol", "ts", "tradePrice", "bid"]]

    print(result)


if __name__ == "__main__":
    main()
