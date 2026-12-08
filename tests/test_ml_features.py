"""Tests for ML feature engineering.

The leakage tests are the important ones. Target leakage produces a model with
an excellent offline score and no serving value, and it is invisible unless
something explicitly checks for it.
"""

from __future__ import annotations

import pytest

from nyc_taxi.ml.features import (
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
    add_geo_features,
    build_training_set,
    build_zone_pair_reference,
    time_based_split,
)
from nyc_taxi.quality.expectations import silver_trip_expectations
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
def silver(raw_trips, dim_zone):
    typed = derive_trip_metrics(add_trip_key(cast_raw_trips(raw_trips)))
    clean, _ = split_quarantine(typed, silver_trip_expectations())
    enriched = classify_trip(decode_reference_codes(add_time_attributes(clean)))
    # Cached -- see the note in test_aggregations.
    return join_zone_dimension(enriched, dim_zone).cache()


class TestLeakageGuards:
    def test_feature_list_and_leakage_list_are_disjoint(self):
        """A statically-checkable invariant, so it costs nothing to assert.

        If someone adds 'total_amount' to FEATURE_COLUMNS because it boosts
        validation R-squared, this fails immediately with the reason.
        """
        overlap = set(FEATURE_COLUMNS) & LEAKAGE_COLUMNS
        assert not overlap, f"leaking features declared: {sorted(overlap)}"

    def test_target_is_not_also_a_feature(self):
        assert TARGET_COLUMN not in FEATURE_COLUMNS

    def test_training_set_excludes_post_trip_columns(self, silver):
        """The built table must contain no outcome-derived column.

        avg_speed_mph is the dangerous one: it is distance/duration, so it
        encodes the target almost perfectly and would yield a near-perfect
        score from a model that cannot run at serving time.
        """
        training = build_training_set(silver, min_trips=1)
        leaked = LEAKAGE_COLUMNS.intersection(training.columns)
        assert not leaked, f"leakage reached the training set: {sorted(leaked)}"
        assert "avg_speed_mph" not in training.columns

    def test_build_training_set_raises_on_injected_leakage(self, silver, monkeypatch):
        """The runtime guard must actually fire, not just exist.

        Simulates a future edit that adds a leaking column to FEATURE_COLUMNS.
        """
        import nyc_taxi.ml.features as features_mod

        monkeypatch.setattr(features_mod, "FEATURE_COLUMNS", [*FEATURE_COLUMNS, "total_amount"])
        with pytest.raises(ValueError, match="leaking"):
            features_mod.build_training_set(silver, min_trips=1)


class TestGeoFeatures:
    def test_same_borough_detection(self, silver):
        out = add_geo_features(silver)
        row = out.where("total_amount = 26.80").first()
        # Both 142 and 236 are Manhattan.
        assert row["same_borough"] is True

    def test_cross_borough_is_false(self, silver):
        out = add_geo_features(silver)
        # JFK (Queens) -> Murray Hill (Manhattan).
        row = out.where("total_amount = 88.55").first()
        assert row["same_borough"] is False

    def test_same_zone_trip_has_zero_proxy_distance(self, spark):
        from pyspark.sql import functions as F

        df = (
            spark.createDataFrame(
                [(100, 100, 4.0), (100, 200, 4.0)],
                "pickup_location_id INT, dropoff_location_id INT, trip_distance_miles DOUBLE",
            )
            .withColumn("pickup_borough", F.lit("Manhattan"))
            .withColumn("dropoff_borough", F.lit("Manhattan"))
        )
        out = add_geo_features(df).orderBy("dropoff_location_id").collect()
        assert out[0]["haversine_proxy_miles"] == 0.0
        assert out[1]["haversine_proxy_miles"] == pytest.approx(3.4)

    def test_null_borough_does_not_count_as_same(self, spark):
        """Two unknown boroughs are not evidence of a same-borough trip.

        NULL == NULL is NULL in Spark, so without the isNotNull guard this
        column would be NULL rather than False and the model would treat
        unresolved zones as missing data instead of cross-borough.
        """
        from pyspark.sql import functions as F

        df = (
            spark.createDataFrame([(1.0,)], "trip_distance_miles DOUBLE")
            .withColumn("pickup_borough", F.lit(None).cast("string"))
            .withColumn("dropoff_borough", F.lit(None).cast("string"))
            .withColumn("pickup_location_id", F.lit(1))
            .withColumn("dropoff_location_id", F.lit(2))
        )
        assert add_geo_features(df).first()["same_borough"] is False


class TestZonePairReference:
    def test_suppresses_low_support_pairs(self, silver):
        """A median over three trips is noise, not a feature.

        Leaving it NULL is better than feeding the model a confident wrong
        number; gradient boosting handles NULL natively.
        """
        reference = build_zone_pair_reference(silver, min_trips=100)
        assert reference.count() == 0

    def test_includes_pairs_meeting_the_threshold(self, silver):
        reference = build_zone_pair_reference(silver, min_trips=1)
        assert reference.count() > 0
        assert "zone_pair_median_duration" in reference.columns

    def test_reference_is_unique_per_pair(self, silver):
        """A duplicated pair would fan out the join and duplicate training rows."""
        reference = build_zone_pair_reference(silver, min_trips=1)
        distinct = reference.select("pickup_location_id", "dropoff_location_id").distinct().count()
        assert distinct == reference.count()


class TestTrainingSet:
    def test_contains_exactly_the_declared_columns(self, silver):
        training = build_training_set(silver, min_trips=1)
        expected = {"trip_key", "pickup_date", *FEATURE_COLUMNS, TARGET_COLUMN}
        assert set(training.columns) == expected

    def test_drops_rows_without_a_target(self, silver):
        training = build_training_set(silver, min_trips=1)
        assert training.where(f"{TARGET_COLUMN} IS NULL").count() == 0

    def test_does_not_duplicate_rows(self, silver):
        """The zone-pair join must not fan out."""
        training = build_training_set(silver, min_trips=1)
        assert training.select("trip_key").distinct().count() == training.count()


class TestTimeBasedSplit:
    def test_split_is_chronological_with_no_overlap(self, silver):
        """A random split would leak the future into training.

        Since the model predicts tomorrow's trips, only a temporal holdout
        gives an honest score.
        """
        training = build_training_set(silver, min_trips=1)
        train, test = time_based_split(training, "2026-03-12")

        assert train.count() + test.count() == training.count()
        if train.count():
            assert str(train.agg({"pickup_date": "max"}).first()[0]) < "2026-03-12"
        if test.count():
            assert str(test.agg({"pickup_date": "min"}).first()[0]) >= "2026-03-12"
