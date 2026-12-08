"""Silver -> gold: the star schema and the pre-aggregated business marts.

Gold exists so that a dashboard query touches thousands of rows instead of
hundreds of millions. Each function here is one published table, and each one
is a deliberate trade of storage for latency.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

# Percentile accuracy for approx_percentile. 10_000 keeps the error under ~1%
# while staying far cheaper than an exact percentile, which needs a full sort.
_PERCENTILE_ACCURACY = 10_000


def build_fact_trip(df: DataFrame) -> DataFrame:
    """Project the enriched silver record down to the published fact table.

    Explicit column selection rather than ``select("*")``: the fact table is a
    published contract, and a new silver column should not automatically become
    part of it. Adding a column to a widely-queried fact table is a decision,
    not a side effect.
    """
    return df.select(
        "trip_key",
        "pickup_date",
        "pickup_ts",
        "dropoff_ts",
        "pickup_hour",
        "pickup_day_of_week",
        "is_weekend",
        "is_rush_hour",
        "part_of_day",
        "vendor_id",
        "vendor_name",
        "pickup_location_id",
        "dropoff_location_id",
        "pickup_borough",
        "pickup_zone",
        "dropoff_borough",
        "dropoff_zone",
        "borough_corridor",
        "trip_category",
        "is_airport_trip",
        "rate_code_id",
        "rate_code_desc",
        "payment_type_id",
        "payment_type_desc",
        "passenger_count",
        "trip_distance_miles",
        "trip_duration_minutes",
        "avg_speed_mph",
        "fare_amount",
        "tip_amount",
        "tip_percentage",
        "tolls_amount",
        "congestion_surcharge",
        "airport_fee",
        "total_amount",
    )


def daily_zone_revenue(df: DataFrame) -> DataFrame:
    """Revenue and volume per pickup zone per day.

    The grain is (date, zone). Holding the grain explicit matters because a
    double-counted join upstream shows up here as inflated ``trip_count``, and
    the quality gate asserts on exactly that.
    """
    return (
        df.groupBy("pickup_date", "pickup_borough", "pickup_zone", "pickup_location_id")
        .agg(
            F.count("*").alias("trip_count"),
            F.countDistinct("vendor_id").alias("active_vendors"),
            F.round(F.sum("total_amount"), 2).alias("total_revenue"),
            F.round(F.sum("fare_amount"), 2).alias("fare_revenue"),
            F.round(F.sum("tip_amount"), 2).alias("tip_revenue"),
            F.round(F.sum("congestion_surcharge"), 2).alias("congestion_revenue"),
            F.round(F.avg("total_amount"), 2).alias("avg_ticket"),
            F.round(F.avg("trip_distance_miles"), 3).alias("avg_distance_miles"),
            F.round(F.avg("trip_duration_minutes"), 2).alias("avg_duration_minutes"),
            F.round(F.avg("tip_percentage"), 2).alias("avg_tip_pct"),
            # Median resists the long right tail of airport fares far better
            # than the mean, so both are published and the dashboard shows the
            # median by default.
            F.round(
                F.expr(f"approx_percentile(total_amount, 0.5, {_PERCENTILE_ACCURACY})"), 2
            ).alias("median_ticket"),
            F.round(
                F.expr(f"approx_percentile(trip_duration_minutes, 0.95, {_PERCENTILE_ACCURACY})"),
                2,
            ).alias("p95_duration_minutes"),
            F.sum(F.col("is_airport_trip").cast("int")).alias("airport_trip_count"),
        )
        .withColumn(
            "airport_trip_share",
            F.round(F.expr("try_divide(airport_trip_count, trip_count) * 100"), 2),
        )
    )


def hourly_demand(df: DataFrame) -> DataFrame:
    """Pickup demand per zone per hour, with a day-over-day comparison.

    The ``lag`` window gives dispatch a same-hour-yesterday baseline, which is
    the comparison that actually tells you whether 400 pickups at 08:00 is
    unusual. A raw count cannot answer that.
    """
    hourly = df.groupBy("pickup_date", "pickup_hour", "pickup_borough", "pickup_zone").agg(
        F.count("*").alias("pickup_count"),
        F.round(F.sum("total_amount"), 2).alias("hour_revenue"),
        F.round(F.avg("avg_speed_mph"), 2).alias("avg_speed_mph"),
        F.round(F.avg("trip_duration_minutes"), 2).alias("avg_duration_minutes"),
    )

    same_hour_yesterday = Window.partitionBy("pickup_zone", "pickup_hour").orderBy("pickup_date")

    return hourly.withColumn(
        "pickup_count_prev_day", F.lag("pickup_count").over(same_hour_yesterday)
    ).withColumn(
        "pickup_count_dod_pct",
        F.round(
            F.expr("try_divide(pickup_count - pickup_count_prev_day, pickup_count_prev_day) * 100"),
            2,
        ),
    )


def payment_mix(df: DataFrame) -> DataFrame:
    """Payment-method share per borough per day.

    The share is computed with a window over the day/borough partition rather
    than a self-join against a pre-aggregated total. Same result, one shuffle
    instead of two, and no risk of the join fanning out if the totals table
    ever gains a duplicate key.
    """
    by_method = df.groupBy("pickup_date", "pickup_borough", "payment_type_desc").agg(
        F.count("*").alias("trip_count"),
        F.round(F.sum("total_amount"), 2).alias("revenue"),
        F.round(F.avg("tip_percentage"), 2).alias("avg_tip_pct"),
    )

    day_borough = Window.partitionBy("pickup_date", "pickup_borough")

    return (
        by_method.withColumn("_day_trips", F.sum("trip_count").over(day_borough))
        .withColumn("_day_revenue", F.sum("revenue").over(day_borough))
        .withColumn(
            "trip_share_pct",
            F.round(F.expr("try_divide(trip_count, _day_trips) * 100"), 2),
        )
        .withColumn(
            "revenue_share_pct",
            F.round(F.expr("try_divide(revenue, _day_revenue) * 100"), 2),
        )
        .drop("_day_trips", "_day_revenue")
    )


def top_corridors(df: DataFrame, top_n: int = 25) -> DataFrame:
    """The busiest origin -> destination zone pairs, ranked per day."""
    corridors = df.groupBy("pickup_date", "pickup_zone", "dropoff_zone").agg(
        F.count("*").alias("trip_count"),
        F.round(F.avg("total_amount"), 2).alias("avg_fare"),
        F.round(F.avg("trip_duration_minutes"), 2).alias("avg_duration_minutes"),
        F.round(F.avg("trip_distance_miles"), 2).alias("avg_distance_miles"),
    )

    ranked = Window.partitionBy("pickup_date").orderBy(F.col("trip_count").desc())

    return (
        corridors.withColumn("corridor_rank", F.rank().over(ranked))
        .where(F.col("corridor_rank") <= top_n)
        .orderBy("pickup_date", "corridor_rank")
    )


def build_dim_date(spark, start_date: str, end_date: str) -> DataFrame:
    """Generate a conformed date dimension via ``sequence``.

    Generated rather than derived from observed trip dates, so the dimension
    has no gaps on days with zero trips. A date dimension with holes causes
    time-series charts to connect across missing days and hide outages.
    """
    base = spark.sql(
        "SELECT explode(sequence("
        f"to_date('{start_date}'), to_date('{end_date}'), interval 1 day"
        ")) AS date_key"
    )

    return (
        base.withColumn("year", F.year("date_key"))
        .withColumn("quarter", F.quarter("date_key"))
        .withColumn("month", F.month("date_key"))
        .withColumn("month_name", F.date_format("date_key", "MMMM"))
        .withColumn("day_of_month", F.dayofmonth("date_key"))
        .withColumn("day_of_week", F.dayofweek("date_key"))
        .withColumn("day_name", F.date_format("date_key", "EEEE"))
        .withColumn("week_of_year", F.weekofyear("date_key"))
        .withColumn("is_weekend", F.dayofweek("date_key").isin(1, 7))
        .withColumn("year_month", F.date_format("date_key", "yyyy-MM"))
    )
