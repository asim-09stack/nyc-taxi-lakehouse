"""Shared pytest fixtures: a local SparkSession and realistic trip fixtures.

The SparkSession is session-scoped because JVM startup costs several seconds
and creating one per test would dominate the runtime.
"""

from __future__ import annotations

import datetime as dt

import pytest
from pyspark.sql import SparkSession


@pytest.fixture(scope="session")
def spark() -> SparkSession:
    """A local SparkSession tuned for small fixtures.

    Deliberately not Delta-enabled: the transformation tests do not touch
    storage, and loading the Delta extension adds JAR resolution to every run.
    Tests that need Delta build their own session (see test_scd2.py).
    """
    session = (
        SparkSession.builder.appName("nyc_taxi_tests")
        .master("local[2]")
        # The default 200 shuffle partitions would spawn 200 empty tasks per
        # aggregation on a 10-row fixture.
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.default.parallelism", "2")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


# Column order matches TRIP_RAW_SCHEMA so fixtures read like real TLC rows.
RAW_COLUMNS = [
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "RatecodeID",
    "store_and_fwd_flag",
    "PULocationID",
    "DOLocationID",
    "payment_type",
    "fare_amount",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "total_amount",
    "congestion_surcharge",
    "airport_fee",
]


def raw_row(**overrides) -> tuple:
    """Build one raw TLC row, as strings, with sensible defaults.

    Strings throughout, because that is what the CSV feed delivers and what the
    casting logic has to survive. Overriding a single field keeps each test
    focused on the one condition it is about.
    """
    base = {
        "VendorID": "2",
        "tpep_pickup_datetime": "2026-03-10 08:15:00",
        "tpep_dropoff_datetime": "2026-03-10 08:35:00",
        "passenger_count": "1",
        "trip_distance": "3.5",
        "RatecodeID": "1",
        "store_and_fwd_flag": "N",
        "PULocationID": "142",
        "DOLocationID": "236",
        "payment_type": "1",
        "fare_amount": "18.50",
        "extra": "1.00",
        "mta_tax": "0.50",
        "tip_amount": "4.00",
        "tolls_amount": "0.00",
        "improvement_surcharge": "0.30",
        "total_amount": "26.80",
        "congestion_surcharge": "2.50",
        "airport_fee": "0.00",
    }
    base.update({k: (str(v) if v is not None else None) for k, v in overrides.items()})
    return tuple(base[c] for c in RAW_COLUMNS)


@pytest.fixture
def raw_trips(spark):
    """A small raw feed covering the main valid and invalid shapes."""
    rows = [
        # Clean Manhattan rush-hour trip.
        raw_row(),
        # Clean off-peak weekend trip.
        raw_row(
            tpep_pickup_datetime="2026-03-14 22:05:00",
            tpep_dropoff_datetime="2026-03-14 22:19:00",
            PULocationID="161",
            DOLocationID="237",
            trip_distance="2.1",
            fare_amount="12.00",
            tip_amount="0.00",
            payment_type="2",
            total_amount="15.80",
        ),
        # JFK airport run.
        raw_row(
            tpep_pickup_datetime="2026-03-11 14:00:00",
            tpep_dropoff_datetime="2026-03-11 14:52:00",
            PULocationID="132",
            DOLocationID="170",
            trip_distance="17.9",
            RatecodeID="2",
            fare_amount="70.00",
            tip_amount="14.00",
            airport_fee="1.75",
            total_amount="88.55",
        ),
        # Reversed timestamps -> quarantine.
        raw_row(
            tpep_pickup_datetime="2026-03-10 09:00:00",
            tpep_dropoff_datetime="2026-03-10 08:50:00",
            total_amount="9.99",
        ),
        # Zero distance -> quarantine.
        raw_row(trip_distance="0.0", total_amount="7.30"),
        # Unparseable numeric -> try_cast NULL -> quarantine.
        raw_row(trip_distance="N/A", total_amount="11.11"),
        # Out-of-range zone id -> quarantine.
        raw_row(PULocationID="999", total_amount="13.13"),
        # Implausible passenger count -> WARN only, row is kept.
        raw_row(passenger_count="77", total_amount="21.21"),
    ]
    return spark.createDataFrame(rows, RAW_COLUMNS)


@pytest.fixture
def dim_zone(spark):
    """An SCD2 zone dimension with one zone that was renamed mid-history.

    Zone 142 has two versions: this is what makes the point-in-time join
    testable. A dimension where every row is current would pass a buggy
    current-row-only join just as happily.
    """
    high = dt.datetime(9999, 12, 31)
    rows = [
        # location_id, borough, zone_name, service_zone, valid_from, valid_to, is_current
        (
            142,
            "Manhattan",
            "Lincoln Sq East (old)",
            "Yellow Zone",
            dt.datetime(2020, 1, 1),
            dt.datetime(2026, 3, 12),
            False,
        ),
        (
            142,
            "Manhattan",
            "Lincoln Square East",
            "Yellow Zone",
            dt.datetime(2026, 3, 12),
            high,
            True,
        ),
        (
            236,
            "Manhattan",
            "Upper East Side North",
            "Yellow Zone",
            dt.datetime(2020, 1, 1),
            high,
            True,
        ),
        (161, "Manhattan", "Midtown Center", "Yellow Zone", dt.datetime(2020, 1, 1), high, True),
        (
            237,
            "Manhattan",
            "Upper East Side South",
            "Yellow Zone",
            dt.datetime(2020, 1, 1),
            high,
            True,
        ),
        (132, "Queens", "JFK Airport", "Airports", dt.datetime(2020, 1, 1), high, True),
        (170, "Manhattan", "Murray Hill", "Yellow Zone", dt.datetime(2020, 1, 1), high, True),
    ]
    schema = (
        "location_id INT, borough STRING, zone_name STRING, service_zone STRING, "
        "valid_from TIMESTAMP, valid_to TIMESTAMP, is_current BOOLEAN"
    )
    return spark.createDataFrame(rows, schema)


@pytest.fixture
def zone_source(spark):
    """Raw zone lookup rows, as the TLC CSV delivers them."""
    rows = [
        ("142", "Manhattan", "Lincoln Square East", "Yellow Zone"),
        ("236", "Manhattan", "Upper East Side North", "Yellow Zone"),
        ("132", "Queens", "JFK Airport", "Airports"),
        # Duplicate key, present in some published vintages.
        ("132", "Queens", "JFK Airport", "Airports"),
        # Unparseable id -> dropped by prepare_zone_source.
        ("not_a_number", "Unknown", "Unknown", "N/A"),
    ]
    return spark.createDataFrame(rows, ["LocationID", "Borough", "Zone", "service_zone"])
