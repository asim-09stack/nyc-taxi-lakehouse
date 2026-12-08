"""SparkSession acquisition that works both on Databricks and locally.

On Databricks a session already exists and must be reused; creating a new one
is an error. Locally, pytest needs a session configured with the Delta
extensions. One function covers both so no module has to know where it runs.
"""

from __future__ import annotations

from pyspark.sql import SparkSession


def get_spark(app_name: str = "nyc_taxi_lakehouse") -> SparkSession:
    """Return the active session, or build a Delta-enabled local one.

    ``getActiveSession()`` is checked first: on a Databricks cluster this
    returns the session the runtime already created, with Unity Catalog
    credentials attached. Falling through to ``builder`` there would either
    return the same session anyway or fail, and the local Delta configuration
    below would be meaningless.
    """
    active = SparkSession.getActiveSession()
    if active is not None:
        return active

    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        # A local box has no reason to plan for 200 shuffle partitions; this is
        # the single biggest speedup for a test suite on small fixtures.
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.default.parallelism", "4")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )


def is_databricks(spark: SparkSession) -> bool:
    """True when running on a Databricks cluster.

    Used to skip Unity-Catalog-only operations (volumes, grants, UC model
    registry) when the same module is imported by the local test suite.
    """
    try:
        return spark.conf.get("spark.databricks.clusterUsageTags.clusterId") is not None
    except Exception:
        return False
