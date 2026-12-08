"""Tests for the data-quality rule definitions themselves.

Rules are code, so they get tested like code. The NULL-handling test below
guards a genuine three-valued-logic trap that would otherwise let bad rows slip
through the quarantine filter unnoticed.
"""

from __future__ import annotations

import pytest

from nyc_taxi.quality.expectations import (
    Severity,
    as_dlt_dict,
    blocking_expectations,
    silver_trip_expectations,
)


class TestRuleDefinitions:
    def test_every_rule_has_a_documented_rationale(self):
        """An undocumented threshold is an unmaintainable one.

        Six months on, nobody remembers why the distance ceiling is 150 miles,
        and the rule gets loosened by whoever is on call.
        """
        for rule in silver_trip_expectations():
            assert rule.rationale.strip(), f"{rule.name} has no rationale"
            assert len(rule.rationale) > 30, f"{rule.name} rationale is too thin"

    def test_rule_names_are_unique(self):
        """DLT keys expectation metrics by name; a collision loses a metric."""
        names = [r.name for r in silver_trip_expectations()]
        assert len(names) == len(set(names))

    def test_thresholds_are_parameterised(self):
        """Config must actually reach the generated SQL."""
        strict = silver_trip_expectations(max_trip_distance_miles=25.0)
        rule = next(r for r in strict if r.name == "plausible_distance")
        assert "25.0" in rule.constraint

    def test_only_key_integrity_is_blocking(self):
        """Blocking rules halt the pipeline, so the set must stay tiny.

        Anything recoverable belongs in quarantine; a broken surrogate key is
        not recoverable because the MERGE cannot be trusted.
        """
        blocking = blocking_expectations(silver_trip_expectations())
        assert [r.name for r in blocking] == ["valid_trip_key"]

    def test_dlt_dict_maps_name_to_constraint(self):
        rules = silver_trip_expectations()
        as_dict = as_dlt_dict(rules)
        assert len(as_dict) == len(rules)
        assert as_dict["valid_trip_key"] == "trip_key IS NOT NULL"

    def test_severities_are_all_used(self):
        """Each severity tier should have at least one member.

        If a tier empties out, the corresponding DLT decorator receives an
        empty dict and the distinction has quietly been lost.
        """
        severities = {r.severity for r in silver_trip_expectations()}
        assert severities == {Severity.WARN, Severity.QUARANTINE, Severity.BLOCKING}


@pytest.mark.spark
class TestNegation:
    def test_negation_treats_null_as_a_violation(self, spark):
        """``NOT (c)`` is NULL when c is NULL, which passes the filter.

        This is the subtle bug ``negated()`` exists to prevent: a row with a
        NULL pickup timestamp would evaluate ``NOT(dropoff > pickup)`` to NULL,
        the quarantine filter would not match it, and it would reach silver.
        Coalescing to FALSE first makes 'unknown' a violation.
        """
        rule = next(r for r in silver_trip_expectations() if r.name == "pickup_before_dropoff")

        df = spark.createDataFrame(
            [
                ("2026-03-10 08:00:00", "2026-03-10 08:30:00"),  # valid
                ("2026-03-10 09:00:00", "2026-03-10 08:30:00"),  # reversed
                (None, "2026-03-10 08:30:00"),  # NULL pickup
            ],
            ["pickup_ts_s", "dropoff_ts_s"],
        ).selectExpr(
            "CAST(pickup_ts_s AS TIMESTAMP) AS pickup_ts",
            "CAST(dropoff_ts_s AS TIMESTAMP) AS dropoff_ts",
        )

        violations = df.where(rule.negated()).count()
        assert violations == 2, "the NULL-pickup row must count as a violation"

    def test_every_rule_negation_is_valid_sql(self, spark):
        """Guard against a typo in a constraint reaching production.

        A malformed expectation would fail at pipeline start-up; catching it in
        CI is considerably cheaper.
        """
        from pyspark.sql import functions as F

        schema = (
            "trip_key STRING, pickup_ts TIMESTAMP, dropoff_ts TIMESTAMP, "
            "trip_duration_minutes DOUBLE, trip_distance_miles DOUBLE, "
            "fare_amount DOUBLE, passenger_count INT, pickup_location_id INT, "
            "dropoff_location_id INT, total_amount DOUBLE, extra_amount DOUBLE, "
            "mta_tax DOUBLE, tip_amount DOUBLE, tolls_amount DOUBLE, "
            "improvement_surcharge DOUBLE, congestion_surcharge DOUBLE, "
            "airport_fee DOUBLE"
        )
        empty = spark.createDataFrame([], schema)

        for rule in silver_trip_expectations():
            # Forces Spark to parse and resolve the expression.
            empty.where(rule.negated()).count()
            empty.select(F.expr(rule.constraint)).count()
