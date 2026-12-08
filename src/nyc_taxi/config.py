"""Configuration resolved from Databricks widgets, Spark conf, or defaults.

The same code runs in three contexts -- a DLT pipeline, a Workflow notebook
task, and a local pytest session -- so configuration has to come from whichever
source is available instead of being hardcoded. Precedence is explicit:
constructor argument, then Spark conf (how DLT passes its ``configuration``
block), then the default.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LakehouseConfig:
    """Fully-qualified names for every table the project reads or writes."""

    catalog: str = "taxi_dev"
    bronze_schema: str = "bronze"
    silver_schema: str = "silver"
    gold_schema: str = "gold"
    landing_path: str = "/Volumes/taxi_dev/bronze/landing"

    # Quality thresholds. Trips beyond these bounds are physically possible but
    # overwhelmingly data-entry or meter errors in the TLC feed, so they are
    # quarantined rather than silently averaged into revenue reporting.
    max_trip_distance_miles: float = 150.0
    max_fare_amount: float = 1000.0
    max_trip_duration_minutes: float = 480.0
    min_trip_duration_minutes: float = 1.0
    max_passenger_count: int = 8

    # Streaming dedup needs a bounded state store; 48h covers the TLC's
    # observed late-arrival window with margin.
    late_arrival_watermark: str = "48 hours"

    extra: dict[str, str] = field(default_factory=dict)

    # -- table name helpers -------------------------------------------------
    # Centralising name construction means a catalog rename is a one-line
    # change and typos surface as import errors, not 3am production failures.

    def bronze(self, table: str) -> str:
        return f"{self.catalog}.{self.bronze_schema}.{table}"

    def silver(self, table: str) -> str:
        return f"{self.catalog}.{self.silver_schema}.{table}"

    def gold(self, table: str) -> str:
        return f"{self.catalog}.{self.gold_schema}.{table}"

    @property
    def checkpoint_root(self) -> str:
        """Auto Loader / Structured Streaming checkpoints.

        Stored under the bronze volume so checkpoint lifecycle is governed by
        the same Unity Catalog permissions as the data itself.
        """
        return f"/Volumes/{self.catalog}/{self.bronze_schema}/_checkpoints"


def _conf(spark, key: str) -> str | None:
    """Read a Spark conf key, tolerating its absence.

    DLT exposes its ``configuration`` block through Spark conf. Outside DLT the
    keys simply are not set, and Spark raises rather than returning None.
    """
    try:
        value = spark.conf.get(key)
    except Exception:
        return None
    return value or None


def load_config(spark=None, **overrides) -> LakehouseConfig:
    """Build a config from explicit overrides, then Spark conf, then defaults.

    >>> load_config(catalog="taxi_prod").gold("fact_trip")
    'taxi_prod.gold.fact_trip'
    """
    defaults = LakehouseConfig()
    resolved: dict[str, object] = {}

    string_keys = {
        "catalog": "taxi.catalog",
        "bronze_schema": "taxi.bronze_schema",
        "silver_schema": "taxi.silver_schema",
        "gold_schema": "taxi.gold_schema",
        "landing_path": "taxi.landing_path",
    }
    float_keys = {
        "max_trip_distance_miles": "taxi.max_trip_distance_miles",
        "max_fare_amount": "taxi.max_fare_amount",
        "max_trip_duration_minutes": "taxi.max_trip_duration_minutes",
    }

    for attr, conf_key in string_keys.items():
        value = overrides.get(attr) or (_conf(spark, conf_key) if spark else None)
        resolved[attr] = value or getattr(defaults, attr)

    for attr, conf_key in float_keys.items():
        value = overrides.get(attr) or (_conf(spark, conf_key) if spark else None)
        resolved[attr] = float(value) if value is not None else getattr(defaults, attr)

    return LakehouseConfig(**resolved)  # type: ignore[arg-type]
