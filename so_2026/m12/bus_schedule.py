#! /usr/bin/env python

# from https://stackoverflow.com/q/80023471

from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, create_engine

TEMP = Path("/tmp")
DB_FILE = TEMP / "transit_data.db"
FEED_DIR = TEMP / "k/cta"
# curl -O https://www.transitchicago.com/downloads/sch_data/google_transit.zip


def get_db_engine() -> Engine:
    return create_engine(f"sqlite:///{DB_FILE}")


def load_gtfs_data_to_sqlite() -> None:
    """ETL of the GTFS feed."""
    engine = get_db_engine()
    tables = ["agency", "routes", "stops", "trips", "stop_times"]

    for table in tables:
        df = pd.read_csv(f"{FEED_DIR}/{table}.txt")
        df.to_sql(table, engine, if_exists="replace", index=False)


def get_route_info(route_id: str) -> pd.DataFrame:
    engine = get_db_engine()
    query = """
    SELECT r.route_short_name, r.route_long_name, a.agency_name
    FROM routes r
    JOIN agency a ON r.agency_id = a.agency_id
    WHERE r.route_id = ?
    """
    return pd.read_sql(query, engine, params=(route_id,))


def get_stop_info(stop_id: str) -> pd.DataFrame:
    engine = get_db_engine()
    query = "SELECT stop_name, stop_lat, stop_lon FROM stops WHERE stop_id = ?"
    return pd.read_sql(query, engine, params=(stop_id,))


def demo() -> None:
    if not DB_FILE.exists():
        load_gtfs_data_to_sqlite()

    print("Route information:")
    print(get_route_info("1"))


if __name__ == "__main__":
    demo()
