# Databricks notebook source
# MAGIC %md
# MAGIC # Delta Lake table maintenance
# MAGIC
# MAGIC Wired into the Workflow as `table_maintenance`, downstream of the quality
# MAGIC gate so a maintenance failure never blocks fresh data from publishing.
# MAGIC
# MAGIC This is the layer that separates a lakehouse that stays fast from one that
# MAGIC degrades for a quarter and then gets blamed on "Spark being slow".
# MAGIC
# MAGIC | Operation | Problem it solves |
# MAGIC |---|---|
# MAGIC | `OPTIMIZE` | Streaming writes one file per micro-batch; thousands of small files make every scan metadata-bound |
# MAGIC | Liquid clustering | Data skipping on high-cardinality columns that cannot be partition keys |
# MAGIC | `VACUUM` | Reclaims storage from files no longer referenced by any retained version |
# MAGIC | `ANALYZE` | Fresh statistics, so the optimiser picks the right join strategy |

# COMMAND ----------

dbutils.widgets.text("catalog", "taxi_dev", "Catalog")
dbutils.widgets.text("vacuum_retention_hours", "168", "VACUUM retention (hours)")
dbutils.widgets.dropdown("run_vacuum", "true", ["true", "false"], "Run VACUUM")

# COMMAND ----------

from nyc_taxi.config import load_config

config = load_config(spark, catalog=dbutils.widgets.get("catalog"))
retention_hours = int(dbutils.widgets.get("vacuum_retention_hours"))
run_vacuum = dbutils.widgets.get("run_vacuum") == "true"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Measure before acting
# MAGIC
# MAGIC `DESCRIBE DETAIL` gives file count and average file size. The number to
# MAGIC watch is average size: Delta targets ~128MB–1GB files, and an average in
# MAGIC the low megabytes means the table is small-file bound and every query is
# MAGIC paying listing overhead rather than reading data.

# COMMAND ----------

MANAGED_TABLES = [
    config.bronze("trips_raw"),
    config.silver("trips_clean"),
    config.silver("trips_quarantine"),
    config.gold("fact_trip"),
    config.gold("agg_daily_zone_revenue"),
]


def table_detail(table: str) -> dict | None:
    """File-level health for one table, or None if it does not exist yet."""
    if not spark.catalog.tableExists(table):
        return None
    row = spark.sql(f"DESCRIBE DETAIL {table}").first()
    size_mb = (row["sizeInBytes"] or 0) / 1_048_576
    files = row["numFiles"] or 0
    return {
        "table": table,
        "files": files,
        "size_mb": round(size_mb, 1),
        "avg_file_mb": round(size_mb / files, 2) if files else 0.0,
    }


before = [d for d in (table_detail(t) for t in MANAGED_TABLES) if d]
for detail in before:
    print(detail)

# COMMAND ----------

# MAGIC %md
# MAGIC ## OPTIMIZE with clustering
# MAGIC
# MAGIC Z-ORDER and liquid clustering both improve data skipping, but they are not
# MAGIC interchangeable:
# MAGIC
# MAGIC - **Z-ORDER** re-sorts the whole table on every `OPTIMIZE`. Changing the
# MAGIC   column set means a full rewrite, so the choice is effectively permanent.
# MAGIC - **Liquid clustering** is incremental and the keys can be changed with
# MAGIC   `ALTER TABLE ... CLUSTER BY` without rewriting history.
# MAGIC
# MAGIC New tables here use liquid clustering. The code below detects which scheme
# MAGIC a table uses, because issuing `ZORDER BY` against a liquid-clustered table
# MAGIC is an error.

# COMMAND ----------

# Columns analysts actually filter on, per table.
CLUSTER_KEYS = {
    config.silver("trips_clean"): ["pickup_date", "pickup_location_id"],
    config.gold("fact_trip"): ["pickup_date", "pickup_location_id", "dropoff_location_id"],
    config.gold("agg_daily_zone_revenue"): ["pickup_date"],
}


def is_liquid_clustered(table: str) -> bool:
    """True when the table manages its own clustering."""
    try:
        properties = spark.sql(f"DESCRIBE DETAIL {table}").first()
        return bool(properties["clusteringColumns"])
    except Exception:
        return False


for table in MANAGED_TABLES:
    if not spark.catalog.tableExists(table):
        print(f"skip (missing): {table}")
        continue

    keys = CLUSTER_KEYS.get(table)

    if is_liquid_clustered(table):
        # Liquid clustering: plain OPTIMIZE compacts and clusters together.
        spark.sql(f"OPTIMIZE {table}")
        print(f"OPTIMIZE (liquid)  {table}")
    elif keys:
        spark.sql(f"OPTIMIZE {table} ZORDER BY ({', '.join(keys)})")
        print(f"OPTIMIZE ZORDER    {table}  keys={keys}")
    else:
        spark.sql(f"OPTIMIZE {table}")
        print(f"OPTIMIZE (compact) {table}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## VACUUM
# MAGIC
# MAGIC **The irreversible one.** VACUUM physically deletes files that no retained
# MAGIC version references, which destroys time travel beyond the retention
# MAGIC window. A 7-day default is the trade: enough history to recover from a bad
# MAGIC load discovered on Monday morning, not so much that storage grows without
# MAGIC bound.
# MAGIC
# MAGIC Never shorten this to chase a storage bill without checking that no
# MAGIC downstream consumer reads an older version, and never below the longest
# MAGIC running query — vacuuming files out from under an active reader fails it.

# COMMAND ----------

if run_vacuum:
    for table in MANAGED_TABLES:
        if not spark.catalog.tableExists(table):
            continue
        # DRY RUN first: reports what would be deleted without deleting it.
        pending = spark.sql(f"VACUUM {table} RETAIN {retention_hours} HOURS DRY RUN")
        print(f"{table}: {pending.count()} file(s) eligible for deletion")
        spark.sql(f"VACUUM {table} RETAIN {retention_hours} HOURS")
else:
    print("VACUUM skipped by parameter.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Refresh statistics
# MAGIC
# MAGIC Stale statistics are why a join that was a broadcast last month became a
# MAGIC sort-merge this month. `ANALYZE` is cheap relative to one bad query plan
# MAGIC repeated in a dashboard.

# COMMAND ----------

for table in [config.gold("fact_trip"), config.silver("trips_clean")]:
    if spark.catalog.tableExists(table):
        spark.sql(f"ANALYZE TABLE {table} COMPUTE STATISTICS FOR ALL COLUMNS")
        print(f"ANALYZE {table}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Report the improvement
# MAGIC
# MAGIC File count down and average file size up is the signal that maintenance
# MAGIC did something. Logging it each run turns table health into a time series
# MAGIC rather than a thing someone checks after a complaint.

# COMMAND ----------

after = {d["table"]: d for d in (table_detail(t) for t in MANAGED_TABLES) if d}

for prior in before:
    now = after.get(prior["table"])
    if not now:
        continue
    print(
        f"{prior['table']}\n"
        f"    files     {prior['files']:>6} -> {now['files']:>6}\n"
        f"    avg MB    {prior['avg_file_mb']:>6} -> {now['avg_file_mb']:>6}"
    )
