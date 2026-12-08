"""Silver enrichment: time attributes, zone resolution, trip classification."""

from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from nyc_taxi.schemas import PAYMENT_TYPE_LOOKUP, RATE_CODE_LOOKUP, VENDOR_LOOKUP

# Zone IDs the TLC assigns to the airports. Airport trips have a different fare
# structure (flat JFK rate, Newark surcharge) and different demand curve, so
# they are isolated as a first-class category rather than left to analysts to
# rediscover from rate codes.
JFK_ZONE_IDS = frozenset({132})
LGA_ZONE_IDS = frozenset({138})
EWR_ZONE_IDS = frozenset({1})
AIRPORT_ZONE_IDS = JFK_ZONE_IDS | LGA_ZONE_IDS | EWR_ZONE_IDS


def add_time_attributes(df: DataFrame) -> DataFrame:
    """Derive the calendar and time-of-day attributes reporting slices on."""
    out = (
        df.withColumn("pickup_hour", F.hour("pickup_ts"))
        .withColumn("pickup_year", F.year("pickup_ts"))
        .withColumn("pickup_month", F.month("pickup_ts"))
        # dayofweek: 1=Sunday .. 7=Saturday in Spark.
        .withColumn("pickup_day_of_week", F.dayofweek("pickup_ts"))
        .withColumn("pickup_day_name", F.date_format("pickup_ts", "EEEE"))
        .withColumn("is_weekend", F.dayofweek("pickup_ts").isin(1, 7))
    )

    out = out.withColumn(
        "part_of_day",
        F.when(F.col("pickup_hour").between(5, 11), "morning")
        .when(F.col("pickup_hour").between(12, 16), "afternoon")
        .when(F.col("pickup_hour").between(17, 21), "evening")
        .otherwise("night"),
    )

    # Weekday commuter peaks. Used as a model feature and as the dimension the
    # surge-pricing analysis groups by.
    out = out.withColumn(
        "is_rush_hour",
        (~F.col("is_weekend"))
        & (F.col("pickup_hour").between(7, 9) | F.col("pickup_hour").between(16, 19)),
    )

    return out


def _decode(column: str, lookup: dict[int, str], fallback: str = "Unknown") -> Column:
    """Build a CASE expression from a Python lookup dict.

    Generating the CASE rather than joining a tiny table avoids a shuffle (and
    a broadcast) for a decode of fewer than ten values.
    """
    chain = None
    for code, label in lookup.items():
        condition = F.col(column) == F.lit(code)
        chain = (
            F.when(condition, F.lit(label))
            if chain is None
            else chain.when(condition, F.lit(label))
        )
    if chain is None:
        return F.lit(fallback)
    return chain.otherwise(F.lit(fallback))


def decode_reference_codes(df: DataFrame) -> DataFrame:
    """Resolve vendor / rate-code / payment-type integers into labels."""
    return (
        df.withColumn("vendor_name", _decode("vendor_id", VENDOR_LOOKUP))
        .withColumn("rate_code_desc", _decode("rate_code_id", RATE_CODE_LOOKUP))
        .withColumn("payment_type_desc", _decode("payment_type_id", PAYMENT_TYPE_LOOKUP))
    )


def classify_trip(df: DataFrame) -> DataFrame:
    """Tag airport involvement and the borough corridor for each trip."""
    airports = [F.lit(z) for z in sorted(AIRPORT_ZONE_IDS)]
    pickup_is_airport = F.col("pickup_location_id").isin(*airports)
    dropoff_is_airport = F.col("dropoff_location_id").isin(*airports)

    out = (
        df.withColumn("is_airport_pickup", pickup_is_airport)
        .withColumn("is_airport_dropoff", dropoff_is_airport)
        .withColumn("is_airport_trip", pickup_is_airport | dropoff_is_airport)
    )

    out = out.withColumn(
        "trip_category",
        F.when(pickup_is_airport & dropoff_is_airport, "airport_transfer")
        .when(pickup_is_airport, "airport_departure")
        .when(dropoff_is_airport, "airport_arrival")
        .when(F.col("pickup_location_id") == F.col("dropoff_location_id"), "intra_zone")
        .otherwise("city"),
    )

    # Round trips to the same zone are frequently meter errors or waiting
    # fares; flagging them keeps them visible without quarantining revenue.
    return out.withColumn(
        "is_same_zone_trip",
        F.col("pickup_location_id") == F.col("dropoff_location_id"),
    )


def join_zone_dimension(trips: DataFrame, dim_zone: DataFrame) -> DataFrame:
    """Resolve pickup and dropoff zones against the SCD2 zone dimension.

    This is a *point-in-time* join, not a join on the current row. The
    predicate includes ``pickup_ts >= valid_from AND pickup_ts < valid_to``, so
    a trip from 2023 is labelled with the zone name as it was in 2023 even
    after a later reorganisation renamed it.

    Joining on ``is_current = true`` instead would silently restate history
    every time the dimension changed -- which is exactly the bug SCD2 exists to
    prevent, and the reason it is worth the extra predicate here.

    The dimension is ~265 rows, so it is broadcast explicitly rather than left
    to the optimiser's size estimate, which can be wrong for a Delta table
    whose statistics are stale.
    """
    # Open-ended validity sentinel, so a NULL valid_to still compares.
    high_date = F.lit("9999-12-31").cast("timestamp")

    pickup_dim = F.broadcast(
        dim_zone.select(
            F.col("location_id").alias("_pu_id"),
            F.col("borough").alias("pickup_borough"),
            F.col("zone_name").alias("pickup_zone"),
            F.col("service_zone").alias("pickup_service_zone"),
            F.col("valid_from").alias("_pu_valid_from"),
            F.col("valid_to").alias("_pu_valid_to"),
        )
    )

    dropoff_dim = F.broadcast(
        dim_zone.select(
            F.col("location_id").alias("_do_id"),
            F.col("borough").alias("dropoff_borough"),
            F.col("zone_name").alias("dropoff_zone"),
            F.col("service_zone").alias("dropoff_service_zone"),
            F.col("valid_from").alias("_do_valid_from"),
            F.col("valid_to").alias("_do_valid_to"),
        )
    )

    out = trips.join(
        pickup_dim,
        (F.col("pickup_location_id") == F.col("_pu_id"))
        & (F.col("pickup_ts") >= F.col("_pu_valid_from"))
        & (F.col("pickup_ts") < F.coalesce(F.col("_pu_valid_to"), high_date)),
        how="left",
    ).drop("_pu_id", "_pu_valid_from", "_pu_valid_to")

    out = out.join(
        dropoff_dim,
        (F.col("dropoff_location_id") == F.col("_do_id"))
        & (F.col("pickup_ts") >= F.col("_do_valid_from"))
        & (F.col("pickup_ts") < F.coalesce(F.col("_do_valid_to"), high_date)),
        how="left",
    ).drop("_do_id", "_do_valid_from", "_do_valid_to")

    return out.withColumn(
        "borough_corridor",
        F.concat_ws(
            " -> ",
            F.coalesce(F.col("pickup_borough"), F.lit("Unknown")),
            F.coalesce(F.col("dropoff_borough"), F.lit("Unknown")),
        ),
    )
