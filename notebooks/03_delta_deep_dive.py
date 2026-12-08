# Databricks notebook source
# MAGIC %md
# MAGIC # Delta Lake: the features that make the lakehouse work
# MAGIC
# MAGIC A demonstration notebook, not part of the scheduled pipeline. Each section
# MAGIC covers one Delta capability, what problem it solves, and the trade-off
# MAGIC that comes with it.
# MAGIC
# MAGIC Everything here runs against a scratch table so nothing touches the
# MAGIC pipeline's data.

# COMMAND ----------

dbutils.widgets.text("catalog", "taxi_dev", "Catalog")
dbutils.widgets.text("schema", "sandbox", "Schema")

# COMMAND ----------

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
TABLE = f"{CATALOG}.{SCHEMA}.delta_demo_trips"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"DROP TABLE IF EXISTS {TABLE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. ACID transactions
# MAGIC
# MAGIC The foundation. On plain Parquet in object storage, a reader hitting the
# MAGIC directory mid-write sees a partial dataset and silently returns wrong
# MAGIC results. Delta's transaction log makes each commit atomic: a reader sees
# MAGIC either the version before or the version after, never a mix.
# MAGIC
# MAGIC This is what makes concurrent streaming writes and interactive queries on
# MAGIC the same table safe.

# COMMAND ----------

spark.sql(f"""
    CREATE TABLE {TABLE} (
      trip_key      STRING NOT NULL,
      pickup_date   DATE,
      pickup_zone   STRING,
      fare_amount   DOUBLE,
      total_amount  DOUBLE,
      -- A generated column: Delta computes and maintains it, and the optimiser
      -- can skip files using it even when the query filters on pickup_date.
      pickup_month  DATE GENERATED ALWAYS AS (date_trunc('MONTH', pickup_date))
    )
    USING DELTA
    -- CLUSTER BY instead of PARTITIONED BY: liquid clustering handles
    -- high-cardinality keys and can be changed later without a rewrite.
    CLUSTER BY (pickup_date, pickup_zone)
    TBLPROPERTIES (
      'delta.enableChangeDataFeed'      = 'true',
      'delta.enableDeletionVectors'     = 'true',
      'delta.autoOptimize.optimizeWrite'= 'true'
    )
    COMMENT 'Scratch table for the Delta feature walkthrough.'
""")

spark.sql(f"DESCRIBE DETAIL {TABLE}").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ### NOT NULL is enforced
# MAGIC
# MAGIC Unlike a Hive table, where constraints are decoration, Delta rejects the
# MAGIC write. The guarantee is what lets downstream code skip defensive NULL
# MAGIC checks on the key.

# COMMAND ----------

import datetime as dt

spark.sql(f"""
    INSERT INTO {TABLE} (trip_key, pickup_date, pickup_zone, fare_amount, total_amount)
    VALUES
      ('t1', DATE'2026-03-10', 'Midtown Center',        18.5, 26.8),
      ('t2', DATE'2026-03-10', 'JFK Airport',           70.0, 88.6),
      ('t3', DATE'2026-03-11', 'Upper East Side North', 12.0, 15.8)
""")

try:
    spark.sql(f"""
        INSERT INTO {TABLE} (trip_key, pickup_date, fare_amount)
        VALUES (NULL, DATE'2026-03-11', 5.0)
    """)
    print("UNEXPECTED: the NOT NULL constraint did not fire")
except Exception as exc:
    print(f"Rejected as expected: {str(exc)[:160]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Time travel
# MAGIC
# MAGIC Every commit is a readable version. This is the single most valuable
# MAGIC operational feature Delta has: a bad load discovered on Monday is
# MAGIC recoverable without restoring a backup.
# MAGIC
# MAGIC The limit worth remembering: time travel only reaches back as far as
# MAGIC `VACUUM` retention. Vacuum to 1 day and the Monday recovery is gone.

# COMMAND ----------

# A destructive mistake, of the kind that happens with a wrong WHERE clause.
spark.sql(f"UPDATE {TABLE} SET total_amount = 0 WHERE pickup_zone = 'JFK Airport'")

spark.sql(f"DESCRIBE HISTORY {TABLE}").select(
    "version", "timestamp", "operation", "operationMetrics"
).display()

# COMMAND ----------

current_version = spark.sql(f"DESCRIBE HISTORY {TABLE}").first()["version"]
previous_version = current_version - 1

print("After the bad UPDATE:")
spark.sql(f"SELECT trip_key, total_amount FROM {TABLE} ORDER BY trip_key").show()

print(f"As of version {previous_version}:")
spark.sql(
    f"SELECT trip_key, total_amount FROM {TABLE} VERSION AS OF {previous_version} ORDER BY trip_key"
).show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### RESTORE
# MAGIC
# MAGIC Rolls the table back as a *new commit* rather than erasing history, so the
# MAGIC mistake and the recovery are both in the audit trail -- and the restore
# MAGIC itself can be undone.

# COMMAND ----------

spark.sql(f"RESTORE TABLE {TABLE} TO VERSION AS OF {previous_version}")
spark.sql(f"SELECT trip_key, total_amount FROM {TABLE} ORDER BY trip_key").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. MERGE (upsert)
# MAGIC
# MAGIC The operation that makes incremental warehousing possible on object
# MAGIC storage. Before Delta this meant reading a partition, unioning, and
# MAGIC overwriting -- non-atomic and expensive.
# MAGIC
# MAGIC `WHEN MATCHED AND <condition>` is the part people miss: it avoids
# MAGIC rewriting rows whose values have not changed, which keeps the Change Data
# MAGIC Feed free of no-op updates that would wake every downstream consumer.

# COMMAND ----------

spark.sql(f"""
    CREATE OR REPLACE TEMP VIEW incoming AS
    SELECT * FROM VALUES
      ('t2', DATE'2026-03-10', 'JFK Airport',    70.0, 91.00),  -- corrected
      ('t3', DATE'2026-03-11', 'Upper East Side North', 12.0, 15.80),  -- unchanged
      ('t4', DATE'2026-03-12', 'Lincoln Square East',  22.0, 29.50)   -- new
    AS incoming(trip_key, pickup_date, pickup_zone, fare_amount, total_amount)
""")

spark.sql(f"""
    MERGE INTO {TABLE} AS t
    USING incoming AS s
      ON t.trip_key = s.trip_key
    WHEN MATCHED AND t.total_amount <> s.total_amount THEN
      UPDATE SET total_amount = s.total_amount, fare_amount = s.fare_amount
    WHEN NOT MATCHED THEN
      INSERT (trip_key, pickup_date, pickup_zone, fare_amount, total_amount)
      VALUES (s.trip_key, s.pickup_date, s.pickup_zone, s.fare_amount, s.total_amount)
""").display()

spark.sql(f"SELECT * FROM {TABLE} ORDER BY trip_key").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Change Data Feed
# MAGIC
# MAGIC CDF exposes row-level changes between versions, with `_change_type` telling
# MAGIC you insert, update (pre and post image), or delete.
# MAGIC
# MAGIC Why it matters: without it, a downstream consumer must re-read the whole
# MAGIC table to find what changed, or you must hand-maintain an updated_at
# MAGIC column and hope nothing bypasses it. With it, incremental propagation of
# MAGIC *updates and deletes* becomes possible -- streaming alone only handles
# MAGIC appends.

# COMMAND ----------

spark.sql(f"""
    SELECT trip_key, total_amount, _change_type, _commit_version
    FROM table_changes('{TABLE}', 1)
    ORDER BY _commit_version, trip_key, _change_type
""").display()

# COMMAND ----------

# MAGIC %md
# MAGIC Note `update_preimage` and `update_postimage` as a pair. That is what lets
# MAGIC a consumer compute a delta -- for an aggregate, subtract the preimage and
# MAGIC add the postimage, instead of recomputing the group from scratch.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Schema evolution
# MAGIC
# MAGIC The TLC adds surcharge columns periodically. Without evolution, that is a
# MAGIC failed pipeline and a manual `ALTER TABLE` at an awkward hour.
# MAGIC
# MAGIC `mergeSchema` permits *additive* changes only. A type change or a dropped
# MAGIC column still fails, which is correct: those break existing consumers and
# MAGIC should be a deliberate decision.

# COMMAND ----------

from pyspark.sql import functions as F

evolved = (
    spark.table(TABLE)
    .limit(1)
    .withColumn("trip_key", F.lit("t5"))
    .withColumn("cbd_tolling_fee", F.lit(1.50))  # the new column
)

evolved.write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(TABLE)

spark.sql(f"DESCRIBE {TABLE}").display()

# COMMAND ----------

# MAGIC %md
# MAGIC Existing rows read back NULL for the new column -- no backfill, no
# MAGIC rewrite. Delta records the addition in the log and resolves it at read
# MAGIC time.

# COMMAND ----------

spark.sql(f"SELECT trip_key, cbd_tolling_fee FROM {TABLE} ORDER BY trip_key").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Deletion vectors
# MAGIC
# MAGIC Enabled in the table properties above. Without them, deleting one row
# MAGIC rewrites the entire Parquet file containing it -- so a GDPR erasure of a
# MAGIC single record can rewrite hundreds of megabytes.
# MAGIC
# MAGIC Deletion vectors instead record "row N of this file is deleted" in a side
# MAGIC file. The delete becomes near-instant; the space is reclaimed later by
# MAGIC `OPTIMIZE`. The cost is slightly slower reads until then, which is a good
# MAGIC trade for a workload with frequent small deletes.

# COMMAND ----------

spark.sql(f"DELETE FROM {TABLE} WHERE trip_key = 't5'")

spark.sql(f"DESCRIBE HISTORY {TABLE}").select(
    "version", "operation", "operationMetrics"
).limit(1).display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Shallow clone
# MAGIC
# MAGIC A clone copies the metadata, not the data, so it is near-instant and
# MAGIC initially free. Writes to the clone do not touch the source.
# MAGIC
# MAGIC This is how to test a destructive migration against production-shaped data
# MAGIC without copying terabytes or risking the original. The caveat: a shallow
# MAGIC clone depends on the source's files, so vacuuming the source can break it.
# MAGIC Use `DEEP CLONE` for anything that must outlive the source's retention.

# COMMAND ----------

CLONE = f"{CATALOG}.{SCHEMA}.delta_demo_trips_clone"
spark.sql(f"CREATE OR REPLACE TABLE {CLONE} SHALLOW CLONE {TABLE}")

spark.sql(f"DELETE FROM {CLONE} WHERE pickup_zone = 'JFK Airport'")

print(f"source rows: {spark.table(TABLE).count()}")
print(f"clone rows:  {spark.table(CLONE).count()}  (source unaffected)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Data skipping
# MAGIC
# MAGIC Delta stores per-file min/max statistics for the first 32 columns. A
# MAGIC filtered query reads the log, discards files whose ranges cannot match,
# MAGIC and never opens them.
# MAGIC
# MAGIC `num_skipped_files` in the explain output is the number that matters when
# MAGIC tuning clustering keys -- not the wall-clock time, which is noisy on a
# MAGIC small table.

# COMMAND ----------

spark.sql(f"""
    EXPLAIN FORMATTED
    SELECT sum(total_amount) FROM {TABLE} WHERE pickup_date = DATE'2026-03-10'
""").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Clean up

# COMMAND ----------

spark.sql(f"DROP TABLE IF EXISTS {CLONE}")
spark.sql(f"DROP TABLE IF EXISTS {TABLE}")
print("Scratch tables dropped.")
