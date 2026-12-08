"""Tests for bronze -> silver cleansing.

These are the tests that matter most in the project: the cleansing rules decide
which rows reach the warehouse at all, so a silent regression here changes
every published number.
"""

from __future__ import annotations

import datetime as dt

import pytest
from pyspark.sql import functions as F

from nyc_taxi.quality.expectations import silver_trip_expectations
from nyc_taxi.transforms.cleansing import (
    add_trip_key,
    cast_raw_trips,
    deduplicate_trips,
    derive_trip_metrics,
    flag_violations,
    split_quarantine,
)

pytestmark = pytest.mark.spark


@pytest.fixture(scope="module")
def typed(raw_trips):
    """Raw fixture carried through the full cleansing chain.

    Module-scoped and cached: every test here reads the same immutable result,
    and re-planning the chain per test is what pushed the suite past the
    driver heap.
    """
    return derive_trip_metrics(add_trip_key(cast_raw_trips(raw_trips))).cache()


class TestCastRawTrips:
    def test_renames_and_types_columns(self, raw_trips):
        out = cast_raw_trips(raw_trips)
        types = dict(out.dtypes)

        assert types["pickup_ts"] == "timestamp"
        assert types["trip_distance_miles"] == "double"
        assert types["pickup_location_id"] == "int"
        assert types["store_and_fwd"] == "boolean"
        # The raw TLC names must not survive into silver.
        assert "VendorID" not in out.columns
        assert "tpep_pickup_datetime" not in out.columns

    def test_unparseable_numeric_becomes_null_not_an_error(self, raw_trips):
        """try_cast must absorb bad values instead of failing the batch.

        This is the behaviour that keeps one malformed row from taking down an
        entire micro-batch under ANSI mode.
        """
        out = cast_raw_trips(raw_trips)
        nulls = out.where("trip_distance_miles IS NULL").count()
        assert nulls == 1, "the 'N/A' distance row should cast to NULL"

    def test_store_and_fwd_flag_maps_to_boolean(self, spark):
        rows = [("Y",), ("N",), ("",), (None,)]
        df = spark.createDataFrame(rows, ["store_and_fwd_flag"])
        out = cast_raw_trips(df).select("store_and_fwd").collect()
        assert [r[0] for r in out] == [True, False, None, None]

    def test_missing_optional_columns_become_typed_nulls(self, spark):
        """Pre-2019 TLC files have no congestion_surcharge column.

        Backfilling across that boundary must not fail on a missing column.
        """
        df = spark.createDataFrame(
            [("2", "2018-05-01 10:00:00", "2018-05-01 10:20:00", "5.0")],
            ["VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime", "trip_distance"],
        )
        out = cast_raw_trips(df)
        assert "congestion_surcharge" in out.columns
        assert out.select("congestion_surcharge").first()[0] is None
        assert dict(out.dtypes)["congestion_surcharge"] == "double"


class TestDeriveTripMetrics:
    def test_duration_in_minutes(self, typed):
        row = typed.where("total_amount = 26.80").first()
        assert row["trip_duration_minutes"] == pytest.approx(20.0)

    def test_speed_is_distance_over_hours(self, typed):
        row = typed.where("total_amount = 26.80").first()
        # 3.5 miles in 20 minutes = 10.5 mph.
        assert row["avg_speed_mph"] == pytest.approx(10.5, abs=0.01)

    def test_tip_percentage_is_against_fare_not_total(self, typed):
        row = typed.where("total_amount = 26.80").first()
        # 4.00 / 18.50 = 21.62%, not 4.00 / 26.80 = 14.93%.
        assert row["tip_percentage"] == pytest.approx(21.62, abs=0.01)

    def test_zero_duration_yields_null_speed_not_infinity(self, spark):
        """try_divide must return NULL rather than Infinity on a zero divisor.

        An infinite speed would propagate into avg() and destroy the metric for
        the whole zone.
        """
        df = spark.createDataFrame(
            [("2", "2026-03-10 08:00:00", "2026-03-10 08:00:00", "1.0")],
            ["VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime", "trip_distance"],
        )
        out = derive_trip_metrics(cast_raw_trips(df)).first()
        assert out["trip_duration_minutes"] == 0.0
        assert out["avg_speed_mph"] is None


class TestTripKey:
    def test_key_is_deterministic(self, raw_trips):
        """The same input must always hash to the same key.

        This is what makes reprocessing a file a MERGE rather than a duplicate.
        """
        first = add_trip_key(cast_raw_trips(raw_trips))
        second = add_trip_key(cast_raw_trips(raw_trips))
        assert sorted(r[0] for r in first.select("trip_key").collect()) == sorted(
            r[0] for r in second.select("trip_key").collect()
        )

    def test_distinct_trips_get_distinct_keys(self, typed):
        total = typed.count()
        distinct = typed.select("trip_key").distinct().count()
        assert distinct == total

    def test_null_components_do_not_collide(self, spark):
        """concat_ws skips NULLs, which would make these two rows collide.

        Coalescing to a sentinel before hashing is what prevents it, and this
        test is the only thing standing between that detail and a silent
        dedup bug.
        """
        rows = [
            (1, None, 236, 10.0),
            (1, 236, None, 10.0),
        ]
        df = (
            spark.createDataFrame(
                rows,
                "vendor_id INT, pickup_location_id INT, "
                "dropoff_location_id INT, total_amount DOUBLE",
            )
            .withColumn("pickup_ts", F.lit(None).cast("timestamp"))
            .withColumn("dropoff_ts", F.lit(None).cast("timestamp"))
        )

        keys = [r[0] for r in add_trip_key(df).select("trip_key").collect()]
        assert keys[0] != keys[1]


class TestDeduplication:
    def test_keeps_newest_ingest_of_a_redelivered_trip(self, spark):
        """A corrected redelivery must win over the original.

        dropDuplicates alone would keep an arbitrary row, making the pipeline
        non-deterministic across reruns.
        """
        rows = [
            ("key-a", 10.0, dt.datetime(2026, 3, 10, 1, 0)),
            ("key-a", 99.0, dt.datetime(2026, 3, 10, 5, 0)),
            ("key-b", 20.0, dt.datetime(2026, 3, 10, 1, 0)),
        ]
        df = spark.createDataFrame(
            rows, "trip_key STRING, total_amount DOUBLE, _ingested_at TIMESTAMP"
        )
        out = deduplicate_trips(df)
        assert out.count() == 2
        kept = out.where("trip_key = 'key-a'").first()
        assert kept["total_amount"] == 99.0

    def test_streaming_without_watermark_is_rejected(self, spark, monkeypatch):
        """Refuse to build an unbounded state store.

        Silently omitting the watermark would produce a stream that works in
        testing and dies in production weeks later.
        """
        df = spark.createDataFrame([("k", 1.0)], "trip_key STRING, total_amount DOUBLE")
        monkeypatch.setattr(type(df), "isStreaming", property(lambda self: True))
        with pytest.raises(ValueError, match="watermark"):
            deduplicate_trips(df, watermark=None)


class TestQuarantine:
    def test_violations_are_named_not_just_counted(self, typed):
        flagged = flag_violations(typed, silver_trip_expectations())
        row = flagged.where("total_amount = 9.99").first()
        assert "pickup_before_dropoff" in row["dq_violations"]

    def test_clean_rows_have_an_empty_violation_array(self, typed):
        flagged = flag_violations(typed, silver_trip_expectations())
        row = flagged.where("total_amount = 26.80").first()
        assert row["dq_violations"] == []

    def test_split_routes_bad_rows_to_quarantine(self, typed):
        clean, quarantined = split_quarantine(typed, silver_trip_expectations())
        # Reversed timestamps, zero distance, unparseable distance, bad zone id.
        assert quarantined.count() == 4
        assert clean.count() == typed.count() - 4

    def test_split_loses_no_rows(self, typed):
        """Every input row must appear in exactly one output.

        The quarantine pattern is only trustworthy if it is lossless.
        """
        clean, quarantined = split_quarantine(typed, silver_trip_expectations())
        assert clean.count() + quarantined.count() == typed.count()

    def test_warn_severity_rows_stay_in_the_clean_set(self, typed):
        """A soft-attribute violation must not drop valid revenue.

        The passenger_count=77 row has correct financials; quarantining it
        would understate revenue, which is worse than a soft flag.
        """
        clean, _ = split_quarantine(typed, silver_trip_expectations())
        row = clean.where("total_amount = 21.21").first()
        assert row is not None, "WARN-only rows must survive the split"
        assert "plausible_passenger_count" in row["dq_violations"]

    def test_quarantine_is_stamped_with_a_timestamp(self, typed):
        _, quarantined = split_quarantine(typed, silver_trip_expectations())
        assert "_quarantined_at" in quarantined.columns
        assert quarantined.first()["_quarantined_at"] is not None
