# Databricks notebook source
# MAGIC %md
# MAGIC # Distributed batch inference
# MAGIC
# MAGIC Wired into the ML job as `batch_score`.
# MAGIC
# MAGIC Training ran on one node in pandas because the data fit. Inference runs
# MAGIC across the cluster, because scoring every trip is embarrassingly parallel
# MAGIC and the row count grows without bound.
# MAGIC
# MAGIC `mlflow.pyfunc.spark_udf` handles the mechanics: it broadcasts the model
# MAGIC to every executor once and exposes it as a vectorised (Arrow-batched)
# MAGIC Spark UDF. The alternative -- collecting to the driver and scoring in
# MAGIC pandas -- is the single most common way an otherwise-fine model pipeline
# MAGIC becomes unshippable.

# COMMAND ----------

dbutils.widgets.text("catalog", "taxi_dev", "Catalog")
dbutils.widgets.text("gold_schema", "gold", "Gold schema")
dbutils.widgets.text("model_name", "taxi_dev.gold.trip_duration_predictor", "UC model")
dbutils.widgets.text("model_alias", "champion", "Model alias")
dbutils.widgets.text("score_days", "1", "Days to score")

# COMMAND ----------

import mlflow
from pyspark.sql import functions as F

from nyc_taxi.config import load_config
from nyc_taxi.ml.features import FEATURE_COLUMNS

config = load_config(
    spark,
    catalog=dbutils.widgets.get("catalog"),
    gold_schema=dbutils.widgets.get("gold_schema"),
)

MODEL_NAME = dbutils.widgets.get("model_name")
MODEL_ALIAS = dbutils.widgets.get("model_alias")
SCORE_DAYS = int(dbutils.widgets.get("score_days"))

mlflow.set_registry_uri("databricks-uc")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Resolve the model by alias, record the version
# MAGIC
# MAGIC The URI references `@champion`, not a pinned version, so a promotion takes
# MAGIC effect without editing this notebook. The resolved version is then written
# MAGIC onto every scored row -- without that, a prediction cannot be traced back
# MAGIC to the model that produced it, which makes investigating a bad prediction
# MAGIC impossible after the next promotion.

# COMMAND ----------

from mlflow.tracking import MlflowClient

client = MlflowClient()
resolved = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

print(f"{model_uri} -> version {resolved.version} (run {resolved.run_id})")

# COMMAND ----------

# env_manager="local" reuses the cluster's libraries. On an ML runtime whose
# versions match training this is both correct and much faster than
# "virtualenv", which rebuilds the model's environment on every executor.
predict_udf = mlflow.pyfunc.spark_udf(
    spark, model_uri=model_uri, result_type="double", env_manager="local"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Score the recent window
# MAGIC
# MAGIC Only the last `score_days` of trips, not the whole fact table. Rescoring
# MAGIC history on every run would be the dominant cost of the job and would
# MAGIC change nothing for rows already scored.

# COMMAND ----------

to_score = spark.table(config.gold("ml_trip_duration_features")).where(
    f"pickup_date >= current_date() - INTERVAL {SCORE_DAYS} DAYS"
)

print(f"Rows to score: {to_score.count():,}")

# COMMAND ----------

scored = (
    to_score.withColumn("predicted_duration_minutes", predict_udf(*FEATURE_COLUMNS))
    .withColumn("model_name", F.lit(MODEL_NAME))
    .withColumn("model_version", F.lit(str(resolved.version)))
    .withColumn("scored_at", F.current_timestamp())
    .select(
        "trip_key",
        "pickup_date",
        "trip_distance_miles",
        "pickup_location_id",
        "dropoff_location_id",
        "trip_duration_minutes",
        "predicted_duration_minutes",
        "model_name",
        "model_version",
        "scored_at",
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Write predictions with a MERGE
# MAGIC
# MAGIC Upsert on `trip_key` rather than append. A rerun of the same day -- after
# MAGIC a promotion, or a retry -- must replace its predictions, not accumulate a
# MAGIC second set that silently doubles every downstream average.

# COMMAND ----------

target = config.gold("trip_duration_predictions")

if not spark.catalog.tableExists(target):
    (
        scored.write.format("delta")
        .option("delta.enableChangeDataFeed", "true")
        .saveAsTable(target)
    )
    print(f"Created {target}")
else:
    scored.createOrReplaceTempView("scored_trips")
    spark.sql(f"""
        MERGE INTO {target} AS t
        USING scored_trips AS s
          ON t.trip_key = s.trip_key
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
    """)
    print(f"Merged into {target}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Monitor for drift
# MAGIC
# MAGIC Trip duration is observed shortly after prediction, so error can be
# MAGIC measured directly rather than inferred from input drift. Writing these
# MAGIC numbers each run makes degradation a trend to alert on, instead of
# MAGIC something noticed when a stakeholder complains the ETAs are wrong.

# COMMAND ----------

spark.sql(f"""
    SELECT
      pickup_date,
      model_version,
      count(*)                                                      AS scored_rows,
      round(avg(abs(predicted_duration_minutes - trip_duration_minutes)), 3) AS mae,
      round(sqrt(avg(pow(predicted_duration_minutes - trip_duration_minutes, 2))), 3) AS rmse,
      round(avg(predicted_duration_minutes - trip_duration_minutes), 3)      AS mean_bias,
      round(approx_percentile(
        abs(predicted_duration_minutes - trip_duration_minutes), 0.95), 3)   AS p95_abs_error
    FROM {target}
    WHERE trip_duration_minutes IS NOT NULL
    GROUP BY pickup_date, model_version
    ORDER BY pickup_date DESC
    LIMIT 14
""").display()

# COMMAND ----------

# MAGIC %md
# MAGIC `mean_bias` is the column to watch, more than MAE. A rising MAE says the
# MAGIC model is less accurate; a `mean_bias` drifting away from zero says it is
# MAGIC systematically wrong in one direction -- consistently optimistic ETAs,
# MAGIC which is the failure users actually notice.
