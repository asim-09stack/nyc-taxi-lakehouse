# Databricks notebook source
# =============================================================================
# DLT -- Gold layer
#
# Materialized views, not streaming tables. The distinction matters:
#
#   Streaming table      -- append-only, incremental, cannot recompute history.
#   Materialized view    -- DLT recomputes (or incrementally refreshes) the full
#                           result, so late-arriving data corrects yesterday's
#                           aggregate instead of leaving it wrong forever.
#
# Aggregates must be restatable. A trip that arrives 30 hours late has to be
# reflected in its own day's revenue total, which an append-only streaming
# aggregate cannot do.
# =============================================================================
import dlt

from nyc_taxi.config import load_config
from nyc_taxi.transforms.aggregations import (
    build_fact_trip,
    daily_zone_revenue,
    hourly_demand,
    payment_mix,
    top_corridors,
)

config = load_config(spark)  # noqa: F821


@dlt.table(
    name="fact_trip",
    comment=(
        "Trip-grain fact table: one row per trip, conformed to the gold "
        "contract. The base for ad-hoc analysis and ML feature generation."
    ),
    table_properties={
        "quality": "gold",
        "delta.autoOptimize.optimizeWrite": "true",
        # Liquid clustering on the columns analysts actually filter by. Unlike
        # partitioning, these can be high-cardinality and can be changed later
        # without rewriting the table.
        "clusterByAuto": "true",
    },
)
@dlt.expect_or_fail("fact_has_trip_key", "trip_key IS NOT NULL")
@dlt.expect("fact_zone_resolved", "pickup_zone IS NOT NULL")
def fact_trip():
    """Published trip fact.

    Reads the silver table as a stream so each update processes only new rows;
    the fact table is append-only at trip grain, so incremental is correct here
    where it would not be for the aggregates below.
    """
    return build_fact_trip(dlt.read_stream("trips_clean"))


@dlt.table(
    name="agg_daily_zone_revenue",
    comment="Daily revenue, volume and ticket distribution per pickup zone.",
    table_properties={"quality": "gold"},
)
@dlt.expect("revenue_non_negative", "total_revenue >= 0")
@dlt.expect("trip_count_positive", "trip_count > 0")
def agg_daily_zone_revenue():
    """The headline revenue mart.

    ``dlt.read`` (batch) rather than ``read_stream``: this is the restatement
    point. Recomputing from the full fact table lets a late trip fix its own
    day's total, which is the whole reason gold is a materialized view.
    """
    return daily_zone_revenue(dlt.read("fact_trip"))


@dlt.table(
    name="agg_hourly_demand",
    comment="Hourly pickup demand per zone with a day-over-day comparison.",
    table_properties={"quality": "gold"},
)
def agg_hourly_demand():
    """Demand curve used by the dispatch dashboard."""
    return hourly_demand(dlt.read("fact_trip"))


@dlt.table(
    name="agg_payment_mix",
    comment="Payment method share by borough and day.",
    table_properties={"quality": "gold"},
)
@dlt.expect("share_within_bounds", "trip_share_pct BETWEEN 0 AND 100")
def agg_payment_mix():
    """Cash-vs-card mix, a leading indicator for tip revenue."""
    return payment_mix(dlt.read("fact_trip"))


@dlt.table(
    name="agg_top_corridors",
    comment="Top 25 origin -> destination zone pairs per day.",
    table_properties={"quality": "gold"},
)
def agg_top_corridors():
    """Busiest corridors, ranked per day."""
    return top_corridors(dlt.read("fact_trip"), top_n=25)
