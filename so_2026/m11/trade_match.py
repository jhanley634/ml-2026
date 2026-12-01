#!/usr/bin/env python

# from https://stackoverflow.com/questions/80019601/match-each-trade-to-latest-quote

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import sqlalchemy as sa
from sqlalchemy import Engine, text

TEMP = Path("/tmp")
DB_TABLE = TEMP / "trading.sqlite"


def _create_tables(engine: Engine) -> None:
    creates = [
        """
        CREATE TABLE  IF NOT EXISTS  trade (
                trade_id     BIGINT    PRIMARY KEY,
                symbol       TEXT      NOT NULL,
                ts           DATETIME  NOT NULL,
                trade_price  FLOAT     NOT NULL,
                FOREIGN KEY (symbol) REFERENCES quote(symbol)
        )
        """,
        "DELETE FROM trade",
        """
        CREATE TABLE  IF NOT EXISTS  quote (
                symbol  TEXT,
                ts      DATETIME,
                bid     FLOAT     NOT NULL,
                PRIMARY KEY (symbol, ts)
        )
        """,
        "CREATE INDEX  IF NOT EXISTS  idx_quote_ts ON quote(ts)",
        "DELETE FROM quote",
    ]
    with engine.connect() as conn:
        for create in creates:
            conn.execute(text(create.strip()))
        conn.commit()


def _get_example_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    tz = ZoneInfo("America/New_York")
    trades = pd.DataFrame(
        {
            "trade_id": [1, 2, 3, 4, 5],
            "symbol": ["A", "A", "B", "B", "C"],
            "ts": [
                datetime(2026, 11, 1, 9, 30, 2, tzinfo=tz),
                datetime(2026, 11, 1, 9, 30, 5, tzinfo=tz),
                datetime(2026, 11, 1, 9, 30, 1, tzinfo=tz),
                datetime(2026, 11, 1, 9, 30, 5, tzinfo=tz),
                datetime(2026, 11, 1, 9, 30, 5, tzinfo=tz),
            ],
            "trade_price": [100.1, 100.3, 200.1, 200.4, 300.0],
        },
    )
    quotes = pd.DataFrame(
        {
            "symbol": ["B", "A", "B", "A"],
            "ts": [
                datetime(2026, 11, 1, 9, 30, 4, tzinfo=tz),
                datetime(2026, 11, 1, 9, 30, 3, tzinfo=tz),
                datetime(2026, 11, 1, 9, 30, 2, tzinfo=tz),
                datetime(2026, 11, 1, 9, 30, 0, tzinfo=tz),
            ],
            "bid": [200.2, 100.2, 200.0, 100.0],
        },
    )
    return trades, quotes


def _store_example_data(engine: Engine) -> tuple[pd.DataFrame, pd.DataFrame]:
    trades, quotes = _get_example_data()
    trades = trades.sort_values(["ts", "symbol"]).reset_index(drop=True)
    quotes = quotes.sort_values(["ts", "symbol"]).reset_index(drop=True)

    _create_tables(engine)
    trades.to_sql("trade", engine, if_exists="append", index=False)
    quotes.to_sql("quote", engine, if_exists="append", index=False)
    return trades, quotes


query_no_null = """
    SELECT
        t.trade_id,
        t.symbol,
        t.ts,
        t.trade_price,
        q.bid
    FROM trade t
    JOIN quote q ON t.symbol = q.symbol
    WHERE q.ts = (
        SELECT MAX(q2.ts)
        FROM quote q2
        WHERE q2.symbol = t.symbol
        AND q2.ts <= t.ts
    )
    ORDER BY t.ts
"""


query_lateral = """
SELECT t.*, q.bid
FROM trade t
LEFT JOIN (
    SELECT t2.symbol, t2.ts as trade_ts, q2.ts as quote_ts, q2.bid
    FROM trade t2
    CROSS JOIN quote q2
    WHERE q2.symbol = t2.symbol
    AND q2.ts <= t2.ts
    AND q2.ts = (
        SELECT MAX(q3.ts)
        FROM quote q3
        WHERE q3.symbol = t2.symbol
        AND q3.ts <= t2.ts
    )
) q ON q.symbol = t.symbol AND q.trade_ts = t.ts
"""


query = """
SELECT t.*, (
        SELECT q.bid
        FROM quote q
        WHERE q.symbol = t.symbol
          AND q.ts <= t.ts
        ORDER BY q.ts DESC
        LIMIT 1
    ) AS bid
FROM trade AS t
ORDER BY t.ts
"""


def main() -> None:
    engine = sa.create_engine(f"sqlite:///{DB_TABLE}")
    trades, quotes = _store_example_data(engine)
    result = pd.merge_asof(
        trades,
        quotes,
        on="ts",
        by="symbol",
        direction="backward",
        allow_exact_matches=True,
    )
    print(result)

    with engine.connect() as conn:
        result = pd.read_sql(query, conn)
        print(result)


if __name__ == "__main__":
    main()
