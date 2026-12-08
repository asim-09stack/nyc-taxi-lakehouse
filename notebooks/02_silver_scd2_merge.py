# Databricks notebook source
# MAGIC %md
# MAGIC # Silver -- SCD Type 2 zone dimension via Delta MERGE
# MAGIC
# MAGIC Wired into the Workflow as `load_zone_dimension`.
# MAGIC
# MAGIC The DLT pipeline builds its own `dim_zone` with `APPLY CHANGES INTO`. This
# MAGIC notebook does the same job with an explicit two-pass MERGE, because that
# MAGIC is the pattern you need for any dimension maintained outside a DLT
# MAGIC pipeline -- which, in practice, is most of them.
# MAGIC
# MAGIC ### Why two passes
# MAGIC
# MAGIC Delta MERGE allows at most one action per matched target row. Closing the
# MAGIC old version and inserting the new one are two actions against the same
# MAGIC match, so a single statement cannot do both:
# MAGIC
# MAGIC 1. **Expire** -- `WHEN MATCHED AND hash <> hash THEN UPDATE` sets
# MAGIC    `valid_to` and clears `is_current`.
# MAGIC 2. **Insert** -- the same join predicate still requires
# MAGIC    `is_current = true`, so the rows just expired no longer match and fall
# MAGIC    through to `WHEN NOT MATCHED`, which inserts the new version.
# MAGIC
# MAGIC Getting this wrong produces a dimension that looks fine and quietly stops
# MAGIC recording history.

# COMMAND ----------

dbutils.widgets.text("catalog", "taxi_dev", "Catalog")
dbutils.widgets.text("silver_schema", "silver", "Silver schema")
dbutils.widgets.text("bronze_schema", "bronze", "Bronze schema")

# COMMAND ----------

from nyc_taxi.config import load_config
from nyc_taxi.ingest.scd2 import (
    current_dimension,
    initialise_dimension,
    merge_scd2,
    prepare_zone_source,
)

config = load_config(
    spark,
    catalog=dbutils.widgets.get("catalog"),
    silver_schema=dbutils.widgets.get("silver_schema"),
    bronze_schema=dbutils.widgets.get("bronze_schema"),
)

TARGET = config.silver("dim_zone_managed")
TRACKED = ["borough", "zone_name", "service_zone"]

# COMMAND ----------

source = prepare_zone_source(spark.table(config.bronze("zones_raw")))
print(f"Source zones: {source.count()}")
source.orderBy("location_id").show(5, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## First run vs. incremental
# MAGIC
# MAGIC The task is idempotent either way: on an unchanged source the MERGE
# MAGIC matches nothing in pass 1 and inserts nothing in pass 2, because the
# MAGIC attribute hashes are identical. That property is what makes a Workflow
# MAGIC retry safe.

# COMMAND ----------

if not spark.catalog.tableExists(TARGET):
    print(f"Initialising {TARGET}")
    initialise_dimension(spark, source, TARGET, TRACKED)
    metrics = {"rows_expired": 0, "rows_inserted": source.count()}
else:
    print(f"Merging changes into {TARGET}")
    metrics = merge_scd2(spark, source, TARGET, tracked_columns=TRACKED)

print(metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verify the SCD2 invariants
# MAGIC
# MAGIC Two properties must hold, and both are silent when broken:
# MAGIC
# MAGIC - **One current row per key.** Two would double every join against the
# MAGIC   dimension and inflate revenue with no error anywhere.
# MAGIC - **No overlapping validity windows.** Overlap makes the point-in-time
# MAGIC   join match twice, with the same effect.

# COMMAND ----------

spark.sql(f"""
    SELECT 'duplicate_current_rows' AS invariant, count(*) AS violations FROM (
        SELECT location_id FROM {TARGET}
        WHERE is_current GROUP BY location_id HAVING count(*) > 1
    )
    UNION ALL
    SELECT 'overlapping_validity_windows', count(*) FROM (
        SELECT a.location_id
        FROM {TARGET} a
        JOIN {TARGET} b
          ON  a.location_id = b.location_id
          AND a.valid_from <> b.valid_from
          AND a.valid_from <  b.valid_to
          AND b.valid_from <  a.valid_to
    )
    UNION ALL
    SELECT 'keys_with_no_current_row', count(*) FROM (
        SELECT location_id FROM {TARGET}
        GROUP BY location_id
        HAVING sum(CASE WHEN is_current THEN 1 ELSE 0 END) = 0
    )
""").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Inspect the history
# MAGIC
# MAGIC Any zone with more than one version has been reorganised by the TLC. The
# MAGIC old rows are what let a 2023 report keep reporting 2023's zone names.

# COMMAND ----------

spark.sql(f"""
    SELECT location_id, zone_name, borough, scd_version,
           valid_from, valid_to, is_current
    FROM {TARGET}
    WHERE location_id IN (
        SELECT location_id FROM {TARGET} GROUP BY location_id HAVING count(*) > 1
    )
    ORDER BY location_id, scd_version
""").display()

# COMMAND ----------

print(f"Current zones: {current_dimension(spark, TARGET).count()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Change Data Feed
# MAGIC
# MAGIC The table enables CDF, so "what changed in the dimension last night?" is
# MAGIC a query rather than an investigation. This is also how a downstream
# MAGIC consumer can incrementally react to dimension changes without rescanning.

# COMMAND ----------

try:
    spark.sql(f"""
        SELECT _change_type, count(*) AS rows
        FROM table_changes('{TARGET}', 1)
        GROUP BY _change_type
    """).display()
except Exception as exc:
    # Expected on the very first run: version 1 does not exist yet.
    print(f"CDF not available yet: {exc}")
