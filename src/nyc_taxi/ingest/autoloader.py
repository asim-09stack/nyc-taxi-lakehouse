"""Auto Loader (``cloudFiles``) reader configuration.

Auto Loader is the piece that makes incremental file ingestion tractable: it
tracks which files it has already seen in a RocksDB checkpoint, so a directory
with two million files does not have to be re-listed on every run.

The options below are the ones that matter in production. They are gathered in
one builder rather than scattered across notebooks, because an inconsistent
``cloudFiles.schemaLocation`` between two readers of the same path is a silent
data-loss bug -- the second reader believes it has already consumed the files.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from nyc_taxi.config import LakehouseConfig


def autoloader_options(
    config: LakehouseConfig,
    stream_name: str,
    file_format: str = "parquet",
    use_file_notification: bool = False,
) -> dict[str, str]:
    """Assemble ``cloudFiles`` options for one named stream.

    ``stream_name`` scopes the schema and checkpoint locations. Each stream
    gets its own directory; sharing one would make two streams fight over the
    same offset log.
    """
    options = {
        "cloudFiles.format": file_format,
        # Schema location is where the inferred schema and its evolution
        # history live. It must be stable across restarts, and unique per
        # stream.
        "cloudFiles.schemaLocation": f"{config.checkpoint_root}/{stream_name}/schema",
        # addNewColumns: when the TLC adds a surcharge column, the stream stops
        # with a clear error, the new column is recorded, and the next run picks
        # it up. The alternative ('rescue') would hide the change inside
        # _rescued_data indefinitely and nobody would notice the new revenue
        # line for months.
        "cloudFiles.schemaEvolutionMode": "addNewColumns",
        # Any value that does not fit the schema is preserved as JSON in
        # _rescued_data instead of being dropped. This is the difference
        # between "we lost 0.3% of rows" and "we can explain every row".
        "rescuedDataColumn": "_rescued_data",
        # Cap files per micro-batch so one monthly backfill drop does not
        # produce a single enormous batch that OOMs the cluster.
        "cloudFiles.maxFilesPerTrigger": "64",
        # Guards against a half-written file being picked up by a listing that
        # races the upstream writer.
        "cloudFiles.includeExistingFiles": "true",
    }

    if file_format == "csv":
        options.update({"header": "true", "cloudFiles.inferColumnTypes": "false"})

    if use_file_notification:
        # Directory listing is O(files) per trigger and degrades badly past a
        # few hundred thousand files. File notification mode subscribes to the
        # cloud provider's event queue instead, so cost is O(new files).
        # It needs extra IAM setup, hence the flag rather than the default.
        options["cloudFiles.useNotifications"] = "true"
        options["cloudFiles.fetchParallelism"] = "8"

    return options


def read_trip_stream(
    spark: SparkSession,
    config: LakehouseConfig,
    run_id: str,
    file_format: str = "parquet",
    schema: str | None = None,
) -> DataFrame:
    """Open the incremental trip stream with full ingest provenance.

    Every row carries where it came from and when it arrived. This is what
    makes a bad upstream file recoverable: find the file name in quarantine,
    ``DELETE FROM bronze WHERE _source_file = ...``, drop it from the Auto
    Loader checkpoint, and replay.
    """
    reader = spark.readStream.format("cloudFiles").options(
        **autoloader_options(config, "trips", file_format)
    )

    if schema is not None:
        # An explicit schema disables inference entirely -- preferable once the
        # feed is stable, since it removes the inference sampling cost and makes
        # type drift an immediate rescued-data event.
        reader = reader.schema(schema)

    return (
        reader.load(config.landing_path)
        # _metadata is a hidden Spark column available on file sources; it
        # avoids the input_file_name() UDF, which does not work reliably inside
        # whole-stage codegen.
        .withColumn("_source_file", F.col("_metadata.file_path"))
        .withColumn("_source_file_size", F.col("_metadata.file_size"))
        .withColumn("_source_file_modified", F.col("_metadata.file_modification_time"))
        .withColumn("_ingested_at", F.current_timestamp())
        .withColumn("_ingest_run_id", F.lit(run_id))
    )


def write_bronze_stream(
    df: DataFrame,
    config: LakehouseConfig,
    target_table: str,
    trigger_once: bool = True,
):
    """Persist the stream to a bronze Delta table.

    ``availableNow`` rather than a continuous trigger: the job is scheduled
    hourly, so the stream should drain everything waiting and exit. Keeping a
    continuous stream alive between hourly drops would bill for idle compute
    and still deliver the same freshness.
    """
    writer = (
        df.writeStream.format("delta")
        .outputMode("append")
        .option("checkpointLocation", f"{config.checkpoint_root}/{target_table}/commits")
        # mergeSchema lets the added columns from schemaEvolutionMode land in
        # the table without a manual ALTER TABLE.
        .option("mergeSchema", "true")
        .queryName(f"bronze_{target_table}")
    )

    if trigger_once:
        writer = writer.trigger(availableNow=True)
    else:
        writer = writer.trigger(processingTime="1 minute")
    return writer.toTable(config.bronze(target_table))
