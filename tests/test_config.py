"""Tests for configuration resolution.

Config is where the dev/prod boundary lives, so a precedence bug here means a
dev run writing to production tables.
"""

from __future__ import annotations

from nyc_taxi.config import LakehouseConfig, load_config


class _FakeConf:
    """Stands in for ``spark.conf``, including its raise-on-missing behaviour."""

    def __init__(self, values: dict[str, str]):
        self._values = values

    def get(self, key: str) -> str:
        if key not in self._values:
            raise Exception(f"key not found: {key}")
        return self._values[key]


class _FakeSpark:
    def __init__(self, values: dict[str, str]):
        self.conf = _FakeConf(values)


class TestTableNaming:
    def test_builds_three_part_names(self):
        config = LakehouseConfig(catalog="taxi_prod")
        assert config.bronze("trips_raw") == "taxi_prod.bronze.trips_raw"
        assert config.silver("trips_clean") == "taxi_prod.silver.trips_clean"
        assert config.gold("fact_trip") == "taxi_prod.gold.fact_trip"

    def test_checkpoint_root_follows_the_catalog(self):
        config = LakehouseConfig(catalog="taxi_staging")
        assert config.checkpoint_root == "/Volumes/taxi_staging/bronze/_checkpoints"

    def test_config_is_immutable(self):
        """Frozen so a notebook cannot mutate the catalog mid-run.

        A reassignment halfway through a job would have part of the output
        landing in one catalog and the rest in another.
        """
        import dataclasses

        import pytest

        config = LakehouseConfig()
        with pytest.raises(dataclasses.FrozenInstanceError):
            config.catalog = "oops"  # type: ignore[misc]


class TestPrecedence:
    def test_explicit_override_wins_over_spark_conf(self):
        """The Workflow's explicit argument must beat ambient conf."""
        spark = _FakeSpark({"taxi.catalog": "from_conf"})
        assert load_config(spark, catalog="explicit").catalog == "explicit"

    def test_spark_conf_is_used_when_no_override(self):
        """This is how DLT's `configuration` block reaches the code."""
        spark = _FakeSpark({"taxi.catalog": "from_conf", "taxi.gold_schema": "gold_v2"})
        config = load_config(spark)
        assert config.catalog == "from_conf"
        assert config.gold_schema == "gold_v2"

    def test_defaults_apply_when_nothing_is_set(self):
        assert load_config(None).catalog == "taxi_dev"

    def test_missing_conf_key_does_not_raise(self):
        """spark.conf.get raises on an absent key rather than returning None.

        Without the try/except in _conf, importing any pipeline module outside
        DLT would blow up.
        """
        config = load_config(_FakeSpark({}))
        assert config.catalog == "taxi_dev"

    def test_numeric_conf_values_are_coerced(self):
        """Spark conf values are always strings; thresholds must be numbers.

        A string threshold would make the generated SQL compare a double
        against a quoted literal.
        """
        spark = _FakeSpark({"taxi.max_fare_amount": "500"})
        config = load_config(spark)
        assert config.max_fare_amount == 500.0
        assert isinstance(config.max_fare_amount, float)
