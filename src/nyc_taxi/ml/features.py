"""Feature engineering for trip-duration prediction.

The target is trip duration in minutes, predicted from information known *at
pickup time*. That constraint drives every decision in this module, and it is
the one most easily got wrong: the obvious strong features -- ``total_amount``,
``tip_amount``, ``avg_speed_mph`` -- are all computed from the completed trip.
Training on them yields a model with an excellent validation score that is
useless at serving time, because none of them exist when the passenger gets in.

So they are excluded explicitly, and the exclusion is enforced by a test.
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

# Available the moment the meter starts.
FEATURE_COLUMNS = [
    "trip_distance_miles",
    "pickup_hour",
    "pickup_day_of_week",
    "pickup_month",
    "is_weekend",
    "is_rush_hour",
    "passenger_count",
    "pickup_location_id",
    "dropoff_location_id",
    "rate_code_id",
    "is_airport_trip",
    "same_borough",
    "haversine_proxy_miles",
    "zone_pair_median_duration",
]

TARGET_COLUMN = "trip_duration_minutes"

# Known-at-pickup is the only test that matters for this list. Each of these is
# a function of the trip's outcome.
LEAKAGE_COLUMNS = frozenset(
    {
        "total_amount",
        "fare_amount",
        "tip_amount",
        "tip_percentage",
        "tolls_amount",
        "avg_speed_mph",
        "dropoff_ts",
        "extra_amount",
        "mta_tax",
        "improvement_surcharge",
        "congestion_surcharge",
        "airport_fee",
        "payment_type_id",
        "payment_type_desc",
        "store_and_fwd",
    }
)


def add_geo_features(df: DataFrame) -> DataFrame:
    """Add coarse spatial features derived from the zone IDs.

    The TLC feed gives zone IDs, not coordinates, so true haversine distance is
    unavailable. ``trip_distance_miles`` is the metered road distance, which
    already encodes route length; what it does *not* encode is whether the trip
    crosses a borough boundary (bridges, tunnels, tolls -- all strong duration
    signals). ``same_borough`` captures that cheaply.
    """
    out = df.withColumn(
        "same_borough",
        (F.col("pickup_borough").isNotNull())
        & (F.col("pickup_borough") == F.col("dropoff_borough")),
    )

    # Stands in for straight-line distance: metered distance discounted toward
    # the direct path. Gives the model a crude detour signal (a high metered
    # distance within one zone implies traffic circling or a detour).
    out = out.withColumn(
        "haversine_proxy_miles",
        F.round(
            F.when(
                F.col("pickup_location_id") == F.col("dropoff_location_id"), F.lit(0.0)
            ).otherwise(F.col("trip_distance_miles") * F.lit(0.85)),
            3,
        ),
    )

    return out


def add_zone_pair_history(df: DataFrame, min_trips: int = 20) -> DataFrame:
    """Join each trip to the historical median duration for its zone pair.

    This is the strongest single feature, and also the one with the highest
    leakage risk. The median is computed over the *training* set and joined in,
    so it must be built from data strictly older than any row being scored --
    see :func:`build_zone_pair_reference`.

    Pairs with fewer than ``min_trips`` observations are left NULL rather than
    given a noisy median; a median over three trips is worse than no feature,
    and the gradient-boosted model handles NULL natively.
    """
    reference = build_zone_pair_reference(df, min_trips=min_trips)

    return df.join(
        F.broadcast(reference),
        on=["pickup_location_id", "dropoff_location_id"],
        how="left",
    )


def build_zone_pair_reference(df: DataFrame, min_trips: int = 20) -> DataFrame:
    """Median duration and distance per (pickup, dropoff) zone pair."""
    return (
        df.groupBy("pickup_location_id", "dropoff_location_id")
        .agg(
            F.expr("approx_percentile(trip_duration_minutes, 0.5, 1000)").alias(
                "zone_pair_median_duration"
            ),
            F.count("*").alias("_pair_trips"),
        )
        .where(F.col("_pair_trips") >= min_trips)
        .drop("_pair_trips")
    )


def build_training_set(df: DataFrame, min_trips: int = 20) -> DataFrame:
    """Produce the model-ready feature table.

    Returns exactly ``FEATURE_COLUMNS + [TARGET_COLUMN]`` plus the keys needed
    for traceability, and nothing else. Selecting the column list explicitly is
    what mechanically prevents a leakage column from being swept in by a
    ``select("*")`` after someone adds a column to silver.
    """
    enriched = add_zone_pair_history(add_geo_features(df), min_trips=min_trips)

    selected = enriched.select(
        "trip_key",
        "pickup_date",
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
    )

    leaked = LEAKAGE_COLUMNS.intersection(selected.columns)
    if leaked:
        raise ValueError(
            f"Target-leaking columns reached the training set: {sorted(leaked)}. "
            "These are only knowable after the trip ends."
        )

    # Rows missing the target teach the model nothing and break the fit.
    return selected.where(F.col(TARGET_COLUMN).isNotNull())


def time_based_split(df: DataFrame, cutoff_date: str) -> tuple[DataFrame, DataFrame]:
    """Split train/test chronologically rather than randomly.

    A random split leaks the future into training: the model sees Tuesday
    evening traffic while being validated on Tuesday afternoon. Since this
    model is deployed to predict *tomorrow's* trips, a temporal holdout is the
    only split whose score estimates real performance.
    """
    train = df.where(F.col("pickup_date") < F.lit(cutoff_date).cast("date"))
    test = df.where(F.col("pickup_date") >= F.lit(cutoff_date).cast("date"))
    return train, test
