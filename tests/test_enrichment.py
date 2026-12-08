"""Tests for silver enrichment: time attributes, classification, SCD2 join."""

from __future__ import annotations

import pytest

from nyc_taxi.transforms.cleansing import add_trip_key, cast_raw_trips, derive_trip_metrics
from nyc_taxi.transforms.enrichment import (
    add_time_attributes,
    classify_trip,
    decode_reference_codes,
    join_zone_dimension,
)

pytestmark = pytest.mark.spark


@pytest.fixture(scope="module")
def enriched(raw_trips):
    """Module-scoped and cached -- see the note in test_cleansing."""
    typed = derive_trip_metrics(add_trip_key(cast_raw_trips(raw_trips)))
    return classify_trip(decode_reference_codes(add_time_attributes(typed))).cache()


class TestTimeAttributes:
    def test_derives_hour_and_day(self, enriched):
        row = enriched.where("total_amount = 26.80").first()
        assert row["pickup_hour"] == 8
        # 2026-03-10 is a Tuesday.
        assert row["pickup_day_name"] == "Tuesday"
        assert row["is_weekend"] is False

    def test_weekend_detection(self, enriched):
        # 2026-03-14 is a Saturday.
        row = enriched.where("total_amount = 15.80").first()
        assert row["is_weekend"] is True

    def test_part_of_day_buckets(self, enriched):
        assert enriched.where("total_amount = 26.80").first()["part_of_day"] == "morning"
        assert enriched.where("total_amount = 15.80").first()["part_of_day"] == "night"
        assert enriched.where("total_amount = 88.55").first()["part_of_day"] == "afternoon"

    def test_rush_hour_excludes_weekends(self, enriched):
        """A Saturday 08:00 trip is not rush hour.

        Rush hour is a commuter pattern. Including weekends would blur the
        signal the surge analysis depends on.
        """
        weekday_8am = enriched.where("total_amount = 26.80").first()
        assert weekday_8am["is_rush_hour"] is True

        saturday_10pm = enriched.where("total_amount = 15.80").first()
        assert saturday_10pm["is_rush_hour"] is False


class TestReferenceDecode:
    def test_decodes_known_codes(self, enriched):
        row = enriched.where("total_amount = 26.80").first()
        assert row["vendor_name"] == "Curb Mobility"
        assert row["rate_code_desc"] == "Standard rate"
        assert row["payment_type_desc"] == "Credit card"

    def test_unknown_code_falls_back_rather_than_nulling(self, spark):
        """An unmapped code must say 'Unknown', not become NULL.

        NULL in a dimension attribute silently drops the row from any
        inner-joined report; a literal 'Unknown' keeps it countable.
        """
        df = spark.createDataFrame(
            [(999, 999, 999)], "vendor_id INT, rate_code_id INT, payment_type_id INT"
        )
        row = decode_reference_codes(df).first()
        assert row["vendor_name"] == "Unknown"
        assert row["payment_type_desc"] == "Unknown"


class TestTripClassification:
    def test_airport_pickup_is_flagged(self, enriched):
        row = enriched.where("total_amount = 88.55").first()
        assert row["is_airport_pickup"] is True
        assert row["is_airport_trip"] is True
        assert row["trip_category"] == "airport_departure"

    def test_city_trip_is_not_airport(self, enriched):
        row = enriched.where("total_amount = 26.80").first()
        assert row["is_airport_trip"] is False
        assert row["trip_category"] == "city"

    def test_same_zone_trip_is_identified(self, spark):
        df = spark.createDataFrame(
            [(100, 100), (100, 200)],
            "pickup_location_id INT, dropoff_location_id INT",
        )
        out = classify_trip(df).collect()
        assert out[0]["trip_category"] == "intra_zone"
        assert out[0]["is_same_zone_trip"] is True
        assert out[1]["is_same_zone_trip"] is False


class TestZoneDimensionJoin:
    def test_resolves_borough_and_zone(self, enriched, dim_zone):
        joined = join_zone_dimension(enriched, dim_zone)
        row = joined.where("total_amount = 88.55").first()
        assert row["pickup_borough"] == "Queens"
        assert row["pickup_zone"] == "JFK Airport"
        assert row["dropoff_zone"] == "Murray Hill"

    def test_point_in_time_join_uses_the_historical_name(self, enriched, dim_zone):
        """A 2026-03-10 trip must get zone 142's name as of that date.

        Zone 142 was renamed on 2026-03-12. A join on is_current would label
        this trip with the new name and silently restate history -- the exact
        bug SCD2 exists to prevent, so this is the test that proves the
        dimension is actually being used correctly.
        """
        joined = join_zone_dimension(enriched, dim_zone)
        row = joined.where("total_amount = 26.80").first()
        assert row["pickup_zone"] == "Lincoln Sq East (old)"

    def test_trip_after_rename_gets_the_new_name(self, spark, dim_zone):
        """The same zone, a later trip, the current name."""
        from pyspark.sql import functions as F

        df = spark.createDataFrame(
            [(142, 236)], "pickup_location_id INT, dropoff_location_id INT"
        ).withColumn("pickup_ts", F.lit("2026-04-01 08:00:00").cast("timestamp"))

        row = join_zone_dimension(df, dim_zone).first()
        assert row["pickup_zone"] == "Lincoln Square East"

    def test_join_does_not_duplicate_rows(self, enriched, dim_zone):
        """A point-in-time join against a 2-version dimension must not fan out.

        If the validity predicate were wrong, zone 142 would match both its
        versions and double every trip from that zone -- inflating revenue
        without any error.
        """
        before = enriched.count()
        after = join_zone_dimension(enriched, dim_zone).count()
        assert after == before

    def test_unknown_zone_is_left_joined_not_dropped(self, enriched, dim_zone):
        """The bad-zone row must survive with a NULL borough.

        An inner join would make malformed rows vanish from the fact table
        without appearing anywhere, which is the worst possible outcome.
        """
        joined = join_zone_dimension(enriched, dim_zone)
        row = joined.where("total_amount = 13.13").first()
        assert row is not None
        assert row["pickup_borough"] is None
        assert row["borough_corridor"].startswith("Unknown")
