"""Explicit schemas for the NYC TLC yellow-taxi feed.

Auto Loader can infer schemas, and this project lets it for the landing zone so
that new upstream columns are captured rather than dropped. But everything from
silver onward is pinned to an explicit ``StructType``.

The reason is a production failure mode: the TLC publishes ``passenger_count``
as a long in some monthly files and a double in others. Under inference a
single file can silently flip a column's type and break every downstream
aggregate. An explicit schema turns that into a rescued-data row instead.
"""

from __future__ import annotations

from pyspark.sql.types import (
    BooleanType,
    DateType,
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

# Columns Auto Loader injects for provenance. Every bronze table carries them,
# which is what makes "which file did this bad row come from?" answerable.
INGEST_METADATA_FIELDS = [
    StructField("_source_file", StringType(), True),
    StructField("_source_file_size", LongType(), True),
    StructField("_source_file_modified", TimestampType(), True),
    StructField("_ingested_at", TimestampType(), True),
    StructField("_ingest_run_id", StringType(), True),
]

# Raw TLC trip record as published. Deliberately permissive: numeric columns are
# read as strings at the edge so a malformed value lands in quarantine with its
# original text intact, rather than becoming a silent NULL.
TRIP_RAW_SCHEMA = StructType(
    [
        StructField("VendorID", StringType(), True),
        StructField("tpep_pickup_datetime", StringType(), True),
        StructField("tpep_dropoff_datetime", StringType(), True),
        StructField("passenger_count", StringType(), True),
        StructField("trip_distance", StringType(), True),
        StructField("RatecodeID", StringType(), True),
        StructField("store_and_fwd_flag", StringType(), True),
        StructField("PULocationID", StringType(), True),
        StructField("DOLocationID", StringType(), True),
        StructField("payment_type", StringType(), True),
        StructField("fare_amount", StringType(), True),
        StructField("extra", StringType(), True),
        StructField("mta_tax", StringType(), True),
        StructField("tip_amount", StringType(), True),
        StructField("tolls_amount", StringType(), True),
        StructField("improvement_surcharge", StringType(), True),
        StructField("total_amount", StringType(), True),
        StructField("congestion_surcharge", StringType(), True),
        StructField("airport_fee", StringType(), True),
    ]
)

# Typed silver record. This is the contract every downstream consumer codes to.
TRIP_SILVER_SCHEMA = StructType(
    [
        StructField("trip_key", StringType(), False),
        StructField("vendor_id", IntegerType(), True),
        StructField("pickup_ts", TimestampType(), False),
        StructField("dropoff_ts", TimestampType(), False),
        StructField("pickup_date", DateType(), False),
        StructField("passenger_count", IntegerType(), True),
        StructField("trip_distance_miles", DoubleType(), True),
        StructField("rate_code_id", IntegerType(), True),
        StructField("store_and_fwd", BooleanType(), True),
        StructField("pickup_location_id", IntegerType(), True),
        StructField("dropoff_location_id", IntegerType(), True),
        StructField("payment_type_id", IntegerType(), True),
        StructField("fare_amount", DoubleType(), True),
        StructField("extra_amount", DoubleType(), True),
        StructField("mta_tax", DoubleType(), True),
        StructField("tip_amount", DoubleType(), True),
        StructField("tolls_amount", DoubleType(), True),
        StructField("improvement_surcharge", DoubleType(), True),
        StructField("congestion_surcharge", DoubleType(), True),
        StructField("airport_fee", DoubleType(), True),
        StructField("total_amount", DoubleType(), True),
        StructField("trip_duration_minutes", DoubleType(), True),
        StructField("avg_speed_mph", DoubleType(), True),
        StructField("tip_percentage", DoubleType(), True),
    ]
)

# Zone reference data (taxi_zone_lookup.csv), source for the SCD2 dimension.
ZONE_RAW_SCHEMA = StructType(
    [
        StructField("LocationID", StringType(), True),
        StructField("Borough", StringType(), True),
        StructField("Zone", StringType(), True),
        StructField("service_zone", StringType(), True),
    ]
)

# ---------------------------------------------------------------------------
# Reference decodes. The TLC publishes these as integer codes only; carrying
# the labels in code keeps the dimension tables self-contained and means a
# mislabelled code is caught by a unit test rather than by an analyst.
# ---------------------------------------------------------------------------
VENDOR_LOOKUP = {
    1: "Creative Mobile Technologies",
    2: "Curb Mobility",
    6: "Myle Technologies",
    7: "Helix",
}

RATE_CODE_LOOKUP = {
    1: "Standard rate",
    2: "JFK",
    3: "Newark",
    4: "Nassau or Westchester",
    5: "Negotiated fare",
    6: "Group ride",
    99: "Unknown",
}

PAYMENT_TYPE_LOOKUP = {
    0: "Flex Fare trip",
    1: "Credit card",
    2: "Cash",
    3: "No charge",
    4: "Dispute",
    5: "Unknown",
    6: "Voided trip",
}
