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


def solution() -> None:
    engine = get_db_engine()

    route_query = """
    SELECT r.route_id, r.route_short_name, r.route_long_name, a.agency_name
    FROM routes r
    JOIN agency a ON r.agency_id = a.agency_id
    ORDER BY r.route_short_name
    """

    all_routes = pd.read_sql(route_query, engine)
    print("\nAll Routes:")
    print(all_routes)

    trip_query = """
    SELECT t.trip_id, t.route_id, t.direction_id, r.route_short_name
    FROM trips t
    JOIN routes r ON t.route_id = r.route_id
    WHERE r.route_id = ?
    LIMIT 5
    """

    trips_for_route = pd.read_sql(trip_query, engine, params=("1",))
    print("\nTrips for route 1:")
    print(trips_for_route)

    stop_query = """
    SELECT st.stop_id, s.stop_name, st.arrival_time, st.departure_time
    FROM stop_times st
    JOIN stops s ON st.stop_id = s.stop_id
    WHERE st.trip_id = ?
    ORDER BY st.stop_sequence
    LIMIT 10
    """

    sample_trip_query = """
    SELECT trip_id FROM trips
    WHERE route_id = '1'
    LIMIT 1 OFFSET 12
    """
    sample_trip_id_raw = pd.read_sql(sample_trip_query, engine).iloc[0, 0]
    sample_trip_id = ""
    if isinstance(sample_trip_id_raw, bytes):
        sample_trip_id = sample_trip_id_raw.decode("utf-8")

    stops_for_trip = pd.read_sql(stop_query, engine, params=(sample_trip_id,))
    print(f"\nStops for trip {sample_trip_id}:")
    print(stops_for_trip)


def demo() -> None:
    print("Route information:")
    print(get_route_info("1"))


if __name__ == "__main__":
    if not DB_FILE.exists():
        load_gtfs_data_to_sqlite()

    solution()
