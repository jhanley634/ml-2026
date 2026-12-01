#!/usr/bin/env python

# from https://stackoverflow.com/questions/80019601/match-each-trade-to-latest-quote

from datetime import datetime
from pathlib import Path

import pandas as pd
import sqlalchemy as sa

TEMP = Path("/tmp")
DB_TABLE = TEMP / "trading.sqlite"


def main() -> None:
    trades = pd.DataFrame(
        {
            "trade_id": [1, 2, 3, 4, 5],
            "symbol": ["A", "A", "B", "B", "C"],
            "ts": [
                datetime(2026, 11, 1, 9, 30, 2),
                datetime(2026, 11, 1, 9, 30, 5),
                datetime(2026, 11, 1, 9, 30, 1),
                datetime(2026, 11, 1, 9, 30, 5),
                datetime(2026, 11, 1, 9, 30, 5),
            ],
            "trade_price": [100.1, 100.3, 200.1, 200.4, 300.0],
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

    engine = sa.create_engine(f"sqlite:///{DB_TABLE}")

    trades.to_sql("trade", engine, if_exists="replace", index=False)
    quotes.to_sql("quote", engine, if_exists="replace", index=False)

    result = pd.merge_asof(
        trades,
        quotes,
        on="ts",
        by="symbol",
        direction="backward",
        allow_exact_matches=True,
    )
    result = result.rename(columns={"ts_x": "ts", "ts_y": "matched_quote_ts"})
    result = result[["trade_id", "symbol", "ts", "trade_price", "bid"]]

    print(result)


if __name__ == "__main__":
    main()
