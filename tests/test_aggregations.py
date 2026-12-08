"""Tests for the gold layer.

The central property under test is grain: an aggregate that does not sum back
to its fact table is a reporting bug that no row-level check can catch.
"""

from __future__ import annotations

import pytest

from nyc_taxi.quality.expectations import silver_trip_expectations
from nyc_taxi.transforms.aggregations import (
    build_dim_date,
    build_fact_trip,
    daily_zone_revenue,
    hourly_demand,
    payment_mix,
    top_corridors,
)
from nyc_taxi.transforms.cleansing import (
    add_trip_key,
    cast_raw_trips,
    derive_trip_metrics,
    split_quarantine,
)
from nyc_taxi.transforms.enrichment import (
    add_time_attributes,
    classify_trip,
    decode_reference_codes,
    join_zone_dimension,
)

pytestmark = pytest.mark.spark


@pytest.fixture(scope="module")
def fact(raw_trips, dim_zone):
    """The full pipeline, end to end, producing a gold fact table.

    Running the real chain rather than hand-building a fact fixture means these
    tests also catch a break in the wiring between stages.
    """
    typed = derive_trip_metrics(add_trip_key(cast_raw_trips(raw_trips)))
    clean, _ = split_quarantine(typed, silver_trip_expectations())
    enriched = classify_trip(decode_reference_codes(add_time_attributes(clean)))
    joined = join_zone_dimension(enriched, dim_zone)
    # Cached: this is the deepest plan in the suite (two non-equi broadcast
    # joins), and every test in this module reads the same immutable result.
    return build_fact_trip(joined).cache()


class TestFactTrip:
    def test_projects_an_explicit_contract(self, fact):
        """The fact table must not leak internal columns.

        Explicit selection is what keeps a new silver column from silently
        becoming part of a published contract.
        """
        assert "dq_violations" not in fact.columns
        assert "_rescued_data" not in fact.columns
        assert "trip_key" in fact.columns
        assert "pickup_borough" in fact.columns

    def test_only_clean_rows_reach_gold(self, fact):
        # 8 fixture rows, 4 quarantined.
        assert fact.count() == 4

    def test_no_null_trip_keys(self, fact):
        assert fact.where("trip_key IS NULL").count() == 0


class TestDailyZoneRevenue:
    def test_grain_is_date_and_zone(self, fact):
        agg = daily_zone_revenue(fact)
        grain = agg.select("pickup_date", "pickup_location_id").distinct().count()
        assert grain == agg.count(), "duplicate rows at the stated grain"

    def test_trip_count_reconciles_to_fact(self, fact):
        """The aggregate must sum back to the fact row count.

        This mirrors the production quality gate's most valuable check, so a
        broken GROUP BY fails in CI rather than in the warehouse.
        """
        assert daily_zone_revenue(fact).agg({"trip_count": "sum"}).first()[0] == fact.count()

    def test_revenue_sums_correctly(self, fact):
        agg = daily_zone_revenue(fact)
        total = agg.agg({"total_revenue": "sum"}).first()[0]
        expected = fact.agg({"total_amount": "sum"}).first()[0]
        assert total == pytest.approx(expected, abs=0.01)

    def test_airport_share_is_a_percentage(self, fact):
        agg = daily_zone_revenue(fact)
        out_of_range = agg.where(
            "airport_trip_share IS NOT NULL "
            "AND (airport_trip_share < 0 OR airport_trip_share > 100)"
        ).count()
        assert out_of_range == 0

    def test_jfk_zone_is_flagged_as_airport(self, fact):
        agg = daily_zone_revenue(fact)
        jfk = agg.where("pickup_location_id = 132").first()
        assert jfk["airport_trip_count"] == 1
        assert jfk["airport_trip_share"] == pytest.approx(100.0)


class TestHourlyDemand:
    def test_day_over_day_is_null_on_the_first_observation(self, fact):
        """There is no prior day to compare against on day one.

        A 0 here instead of NULL would render as a -100% change in the
        dashboard and look like an outage.
        """
        agg = hourly_demand(fact)
        first = agg.orderBy("pickup_date").first()
        assert first["pickup_count_prev_day"] is None
        assert first["pickup_count_dod_pct"] is None

    def test_computes_day_over_day_change(self, spark):
        import datetime as dt

        rows = [
            (dt.date(2026, 3, 10), 8, "Manhattan", "Midtown Center", 10.0, 1.0, 20.0),
            (dt.date(2026, 3, 11), 8, "Manhattan", "Midtown Center", 10.0, 1.0, 20.0),
        ]
        schema = (
            "pickup_date DATE, pickup_hour INT, pickup_borough STRING, "
            "pickup_zone STRING, total_amount DOUBLE, avg_speed_mph DOUBLE, "
            "trip_duration_minutes DOUBLE"
        )
        df = spark.createDataFrame(rows, schema)
        out = hourly_demand(df).orderBy("pickup_date").collect()
        assert out[1]["pickup_count_prev_day"] == 1
        assert out[1]["pickup_count_dod_pct"] == pytest.approx(0.0)


class TestPaymentMix:
    def test_shares_sum_to_100_per_partition(self, fact):
        """Shares within a (date, borough) must total 100%.

        A window over the wrong partition is the classic way this breaks, and
        it produces plausible-looking numbers that are simply wrong.
        """
        agg = payment_mix(fact)
        totals = (
            agg.groupBy("pickup_date", "pickup_borough").agg({"trip_share_pct": "sum"}).collect()
        )
        for row in totals:
            assert row[2] == pytest.approx(100.0, abs=0.05)

    def test_drops_its_window_helper_columns(self, fact):
        agg = payment_mix(fact)
        assert not [c for c in agg.columns if c.startswith("_")]


class TestTopCorridors:
    def test_limits_to_top_n_per_day(self, fact):
        agg = top_corridors(fact, top_n=2)
        per_day = agg.groupBy("pickup_date").count().collect()
        for row in per_day:
            assert row["count"] <= 2

    def test_rank_starts_at_one(self, fact):
        agg = top_corridors(fact, top_n=5)
        assert agg.agg({"corridor_rank": "min"}).first()[0] == 1


class TestDimDate:
    def test_generates_a_contiguous_range(self, spark):
        """The dimension must have no gaps.

        Derived-from-observed-dates dimensions develop holes on zero-trip days,
        which makes time-series charts bridge across outages and hide them.
        """
        dim = build_dim_date(spark, "2026-03-01", "2026-03-31")
        assert dim.count() == 31
        assert dim.select("date_key").distinct().count() == 31

    def test_marks_weekends(self, spark):
        dim = build_dim_date(spark, "2026-03-09", "2026-03-15")
        weekend = dim.where("is_weekend").select("day_name").collect()
        assert {r[0] for r in weekend} == {"Saturday", "Sunday"}

    def test_attributes_are_populated(self, spark):
        row = build_dim_date(spark, "2026-03-10", "2026-03-10").first()
        assert row["year"] == 2026
        assert row["month_name"] == "March"
        assert row["quarter"] == 1
        assert row["year_month"] == "2026-03"
