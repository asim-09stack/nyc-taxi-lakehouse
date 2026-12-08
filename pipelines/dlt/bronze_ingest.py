# Databricks notebook source
# =============================================================================
# DLT -- Bronze layer
#
# Streaming tables fed by Auto Loader. The bronze contract is deliberately
# minimal: land everything, change nothing, record provenance. No filtering and
# no type coercion happen here.
#
# The reason is replayability. If silver's business logic turns out to be wrong
# in three months, bronze still holds the original bytes and silver can be
# rebuilt. If bronze had already dropped the "bad" rows, that history is gone
# for good.
# =============================================================================
import dlt
from pyspark.sql import functions as F

from nyc_taxi.config import load_config

# spark is injected by the DLT runtime; load_config reads the pipeline's
# `configuration` block out of Spark conf.
config = load_config(spark)  # noqa: F821


@dlt.table(
    name="trips_raw",
    comment=(
        "Raw NYC TLC yellow-taxi trips exactly as delivered, plus ingest "
        "provenance. Append-only; never updated or deleted."
    ),
    table_properties={
        "quality": "bronze",
        "delta.enableChangeDataFeed": "true",
        # Auto-optimise keeps the small-file count down: Auto Loader writes one
        # file per micro-batch, and 64 micro-batches an hour becomes 1,500
        # tiny files a day without compaction.
        "delta.autoOptimize.optimizeWrite": "true",
        "delta.autoOptimize.autoCompact": "true",
    },
    partition_cols=["_ingest_date"],
)
def trips_raw():
    """Incrementally ingest new trip files from the UC Volume.

    Partitioned by ingest date rather than pickup date. That is intentional:
    bronze is an arrival log, and partitioning by arrival makes "reprocess
    everything that landed yesterday" a partition prune instead of a full scan.
    Pickup-date partitioning belongs in silver, where the query patterns are
    analytical.
    """
    return (
        spark.readStream.format("cloudFiles")  # noqa: F821
        .option("cloudFiles.format", "parquet")
        .option("cloudFiles.schemaLocation", f"{config.checkpoint_root}/trips/schema")
        .option("cloudFiles.schemaEvolutionMode", "addNewColumns")
        # Unparseable values are preserved as JSON rather than silently nulled.
        .option("rescuedDataColumn", "_rescued_data")
        .option("cloudFiles.maxFilesPerTrigger", "64")
        .load(config.landing_path)
        .select(
            "*",
            F.col("_metadata.file_path").alias("_source_file"),
            F.col("_metadata.file_size").alias("_source_file_size"),
            F.col("_metadata.file_modification_time").alias("_source_file_modified"),
            F.current_timestamp().alias("_ingested_at"),
            F.current_date().alias("_ingest_date"),
        )
    )


@dlt.table(
    name="zones_raw",
    comment="TLC taxi zone lookup reference data (265 zones).",
    table_properties={"quality": "bronze"},
)
def zones_raw():
    """Zone reference data.

    A full read, not a stream: the file is ~265 rows and is republished in
    whole whenever the TLC revises it. Streaming a 12 KB file would add
    checkpoint complexity for no benefit.
    """
    return (
        spark.read.format("csv")  # noqa: F821
        .option("header", "true")
        .option("inferSchema", "false")
        .load(f"{config.landing_path}/reference/taxi_zone_lookup.csv")
        .select(
            "*",
            F.current_timestamp().alias("_ingested_at"),
        )
    )


@dlt.view(
    name="trips_bronze_health",
    comment="Per-file ingest summary used by the pipeline observability dashboard.",
)
def trips_bronze_health():
    """Surface rescued data per source file.

    A non-zero rescued count is the earliest possible warning that the upstream
    schema changed. Exposing it as a view means the alert can be built in
    Databricks SQL without anyone reading the DLT event log by hand.
    """
    return (
        dlt.read("trips_raw")
        .groupBy("_source_file", "_ingest_date")
        .agg(
            F.count("*").alias("row_count"),
            F.sum(F.when(F.col("_rescued_data").isNotNull(), 1).otherwise(0)).alias(
                "rescued_row_count"
            ),
            F.max("_ingested_at").alias("last_ingested_at"),
        )
        .withColumn(
            "rescued_pct",
            F.round(F.expr("try_divide(rescued_row_count, row_count) * 100"), 3),
        )
    )
