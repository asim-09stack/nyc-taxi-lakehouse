# Databricks notebook source
# MAGIC %md
# MAGIC # Bronze -- Auto Loader incremental ingest
# MAGIC
# MAGIC The imperative counterpart to `pipelines/dlt/bronze_ingest.py`. Both are
# MAGIC in this project deliberately:
# MAGIC
# MAGIC | | DLT streaming table | This notebook |
# MAGIC |---|---|---|
# MAGIC | Orchestration | DLT infers the DAG | You manage the stream |
# MAGIC | Backfill | Full refresh | Replay a file list |
# MAGIC | When to use | Steady-state pipeline | Backfills, one-off repair, debugging |
# MAGIC
# MAGIC When an upstream file turns out to be corrupt, you need the imperative
# MAGIC path: delete the affected rows, drop the file from the checkpoint, replay.
# MAGIC A DLT full refresh would reprocess two years of history to fix one file.

# COMMAND ----------

dbutils.widgets.text("catalog", "taxi_dev", "Catalog")
dbutils.widgets.text("bronze_schema", "bronze", "Bronze schema")
dbutils.widgets.text("landing_path", "/Volumes/taxi_dev/bronze/landing", "Landing path")

# COMMAND ----------

import uuid

from nyc_taxi.config import load_config
from nyc_taxi.ingest.autoloader import (
    autoloader_options,
    read_trip_stream,
    write_bronze_stream,
)

config = load_config(
    spark,
    catalog=dbutils.widgets.get("catalog"),
    bronze_schema=dbutils.widgets.get("bronze_schema"),
    landing_path=dbutils.widgets.get("landing_path"),
)

# Stamped onto every row so a problematic batch is traceable back to this run.
run_id = uuid.uuid4().hex
print(f"Ingest run {run_id} -> {config.bronze('trips_raw')}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## The Auto Loader options that matter
# MAGIC
# MAGIC Printed rather than buried, because `schemaLocation` in particular is a
# MAGIC silent-data-loss footgun: point two different readers at the same
# MAGIC location and the second believes it has already consumed every file.

# COMMAND ----------

for key, value in sorted(autoloader_options(config, "trips").items()):
    print(f"{key:45s} {value}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Read and write the stream
# MAGIC
# MAGIC `trigger(availableNow=True)` drains everything waiting and stops. The job
# MAGIC runs hourly, so an always-on stream would bill for idle compute between
# MAGIC drops and deliver no better freshness.

# COMMAND ----------

stream = read_trip_stream(spark, config, run_id=run_id, file_format="parquet")
query = write_bronze_stream(stream, config, target_table="trips_raw", trigger_once=True)
query.awaitTermination()

print(f"Batches processed: {len(query.recentProgress)}")
for progress in query.recentProgress[-3:]:
    print(f"  rows={progress['numInputRows']:>8}  batch={progress['batchId']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verify the ingest
# MAGIC
# MAGIC A non-zero `rescued_rows` is the earliest warning that the TLC changed its
# MAGIC schema. Worth an alert: it means a column is arriving that the pipeline is
# MAGIC not yet mapping, so revenue may be understated.

# COMMAND ----------

spark.sql(f"""
    SELECT
      _ingest_date,
      count(*)                                            AS rows_ingested,
      count(DISTINCT _source_file)                        AS files,
      sum(CASE WHEN _rescued_data IS NOT NULL THEN 1 ELSE 0 END) AS rescued_rows,
      max(_ingested_at)                                   AS last_ingest
    FROM {config.bronze('trips_raw')}
    WHERE _ingest_run_id = '{run_id}'
    GROUP BY _ingest_date
    ORDER BY _ingest_date DESC
""").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Operational recipe: replay a bad file
# MAGIC
# MAGIC Keep this to hand -- it is the procedure you will actually need at 3am,
# MAGIC and it is the reason bronze stores `_source_file` on every row.
# MAGIC
# MAGIC ```sql
# MAGIC -- 1. Find the damage.
# MAGIC SELECT _source_file, count(*)
# MAGIC FROM taxi_prod.bronze.trips_raw
# MAGIC WHERE _rescued_data IS NOT NULL
# MAGIC GROUP BY _source_file ORDER BY 2 DESC;
# MAGIC
# MAGIC -- 2. Remove the affected rows (Delta makes this a metadata-only delete
# MAGIC --    when the predicate aligns with the partition layout).
# MAGIC DELETE FROM taxi_prod.bronze.trips_raw
# MAGIC WHERE _source_file = 'dbfs:/Volumes/.../yellow_tripdata_2026-03.parquet';
# MAGIC ```
# MAGIC
# MAGIC 3. Move the corrected file into the landing zone under a **new name**.
# MAGIC    Auto Loader keys its checkpoint on the file path, so reusing the name
# MAGIC    means the file is treated as already-seen and silently skipped.
# MAGIC
# MAGIC Time travel makes step 2 reversible if you delete too much:
# MAGIC `RESTORE TABLE taxi_prod.bronze.trips_raw TO VERSION AS OF <n>`.
