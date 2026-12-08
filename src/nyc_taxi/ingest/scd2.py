"""Slowly Changing Dimension Type 2 via Delta MERGE.

DLT's ``APPLY CHANGES INTO`` can do SCD2 declaratively, and the pipeline uses
it for the trip stream. This module implements the same thing by hand for the
zone dimension, for two reasons:

1. It is the pattern you need when the dimension is maintained outside a DLT
   pipeline -- which is most dimensions in most real warehouses.
2. The two-step MERGE below is genuinely subtle, and knowing *why* it takes two
   steps is the difference between a working SCD2 and one that silently loses
   history.

The subtlety: a single MERGE statement cannot both close the current row and
insert its replacement, because Delta MERGE permits at most one action per
matched target row. Closing the old row and inserting the new one are two
actions against the same match. So the work is split:

    Pass 1 -- expire rows whose tracked attributes changed (UPDATE).
    Pass 2 -- insert the new versions (INSERT, keyed to not re-match).
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

# Open-ended validity is represented with a sentinel high date rather than
# NULL. ``ts < valid_to`` then works without a COALESCE in every consumer
# query, and it lets valid_to carry a NOT NULL constraint.
HIGH_DATE = "9999-12-31 00:00:00"


def prepare_zone_source(df: DataFrame) -> DataFrame:
    """Type and normalise the raw zone lookup into dimension shape."""
    return (
        df.select(
            F.expr("try_cast(LocationID AS INT)").alias("location_id"),
            F.trim(F.col("Borough")).alias("borough"),
            F.trim(F.col("Zone")).alias("zone_name"),
            F.trim(F.col("service_zone")).alias("service_zone"),
        )
        .where(F.col("location_id").isNotNull())
        # The published CSV has repeated LocationIDs in some vintages; keeping
        # two rows for one key would make the dimension fan out every join.
        .dropDuplicates(["location_id"])
    )


def add_scd2_hash(df: DataFrame, tracked_columns: list[str]) -> DataFrame:
    """Attach a change-detection hash over the tracked attributes.

    Comparing a single hash is both faster and less error-prone than an
    ``OR``-chain of per-column ``<>`` comparisons -- that chain has to handle
    NULL on both sides for every column, and a missed NULL case means a real
    attribute change never triggers a new version.
    """
    parts = [F.coalesce(F.col(c).cast("string"), F.lit("~")) for c in tracked_columns]
    return df.withColumn("attribute_hash", F.sha2(F.concat_ws("|", *parts), 256))


def initialise_dimension(
    spark: SparkSession, source: DataFrame, target_table: str, tracked_columns: list[str]
) -> None:
    """Create the dimension table with its first version of every row.

    Explicit ``DROP`` then ``CREATE TABLE ... AS SELECT``, rather than
    ``DataFrameWriter.mode("overwrite").saveAsTable()`` or
    ``CREATE OR REPLACE TABLE``.

    Both of those shorter forms are rewritten by Spark into an
    ``OverwriteByExpression(true)`` against the session catalog, which the
    Delta V2 table rejects: *"does not support truncate in batch mode"*. The
    rewrite happens whether or not the table already exists, so neither form is
    usable here.

    The cost is that the drop and the create are two transactions instead of
    one. That is acceptable for this function, which only runs on first load --
    every subsequent run goes through :func:`merge_scd2`, which is atomic. A
    failure between the two statements leaves no table, and re-running
    reinitialises cleanly.
    """
    initial = (
        add_scd2_hash(source, tracked_columns)
        .withColumn("valid_from", F.current_timestamp())
        .withColumn("valid_to", F.lit(HIGH_DATE).cast("timestamp"))
        .withColumn("is_current", F.lit(True))
        .withColumn("scd_version", F.lit(1))
    )

    # Change Data Feed is enabled at creation: it is cheap on a dimension
    # and makes "what changed last night?" a query rather than an
    # investigation.
    view = "_scd2_init_" + target_table.replace(".", "_").replace("-", "_")
    initial.createOrReplaceTempView(view)
    try:
        spark.sql(f"DROP TABLE IF EXISTS {target_table}")
        spark.sql(f"""
            CREATE TABLE {target_table}
            USING DELTA
            COMMENT 'SCD Type 2 dimension maintained by nyc_taxi.ingest.scd2.'
            TBLPROPERTIES (
              'delta.enableChangeDataFeed' = 'true'
            )
            AS SELECT * FROM {view}
        """)
    finally:
        spark.catalog.dropTempView(view)


def merge_scd2(
    spark: SparkSession,
    source: DataFrame,
    target_table: str,
    business_key: str = "location_id",
    tracked_columns: list[str] | None = None,
) -> dict[str, int]:
    """Apply SCD2 changes, returning counts for the run log.

    Idempotent: re-running with unchanged source data matches zero rows in
    pass 1 and inserts zero rows in pass 2, because the attribute hash is
    identical. That property is what makes a retried Workflow task safe.
    """
    tracked_columns = tracked_columns or ["borough", "zone_name", "service_zone"]
    staged = add_scd2_hash(source, tracked_columns)
    staged.createOrReplaceTempView("scd2_source")

    # ---- Pass 1: close out versions whose attributes changed ---------------
    # Only current rows are candidates; already-expired rows are history and
    # must never be touched again.
    expired = spark.sql(
        f"""
        MERGE INTO {target_table} AS target
        USING scd2_source AS source
          ON  target.{business_key} = source.{business_key}
          AND target.is_current = true
        WHEN MATCHED AND target.attribute_hash <> source.attribute_hash THEN
          UPDATE SET
            target.valid_to   = current_timestamp(),
            target.is_current = false
        """
    )

    # ---- Pass 2: insert new and changed rows -------------------------------
    # The join condition still says `is_current = true`. After pass 1 the
    # changed rows have is_current = false, so they no longer match and fall
    # into NOT MATCHED -- which is precisely how the new version gets
    # inserted. Brand-new keys never matched in the first place.
    inserted = spark.sql(
        f"""
        MERGE INTO {target_table} AS target
        USING scd2_source AS source
          ON  target.{business_key} = source.{business_key}
          AND target.is_current = true
        WHEN NOT MATCHED THEN
          INSERT (
            {business_key}, borough, zone_name, service_zone,
            attribute_hash, valid_from, valid_to, is_current, scd_version
          )
          VALUES (
            source.{business_key}, source.borough, source.zone_name, source.service_zone,
            source.attribute_hash, current_timestamp(),
            timestamp('{HIGH_DATE}'), true,
            coalesce(
              (SELECT max(scd_version) + 1 FROM {target_table} h
                WHERE h.{business_key} = source.{business_key}),
              1
            )
          )
        """
    )

    return {
        "rows_expired": _affected(expired, "num_updated_rows"),
        "rows_inserted": _affected(inserted, "num_inserted_rows"),
    }


def _affected(merge_result: DataFrame, column: str) -> int:
    """Pull a row count out of a MERGE's operation metrics.

    Databricks returns these metrics as a DataFrame; open-source Delta returns
    an empty one. Defaulting to -1 signals "not reported" rather than falsely
    logging zero rows changed.
    """
    try:
        if merge_result is None or column not in merge_result.columns:
            return -1
        row = merge_result.first()
        return int(row[column]) if row is not None else -1
    except Exception:
        return -1


def current_dimension(spark: SparkSession, target_table: str) -> DataFrame:
    """The current-version slice, for consumers that do not need history."""
    return spark.table(target_table).where(F.col("is_current"))
