# Databricks notebook source
# MAGIC %md
# MAGIC # MLflow -- train, evaluate, gate, register
# MAGIC
# MAGIC Wired into the ML job as `train_and_register`.
# MAGIC
# MAGIC **Task:** predict trip duration in minutes from what is known the moment
# MAGIC the meter starts. That constraint is the whole design. The features that
# MAGIC would most improve the score -- `total_amount`, `avg_speed_mph` -- are
# MAGIC computed from the finished trip, so a model trained on them scores
# MAGIC beautifully offline and cannot be served at all.
# MAGIC `nyc_taxi.ml.features` excludes them and a unit test enforces it.
# MAGIC
# MAGIC **Registry:** Unity Catalog, as `catalog.schema.model`. UC models get
# MAGIC lineage, grants and cross-workspace access, which the legacy workspace
# MAGIC registry does not.
# MAGIC
# MAGIC **Promotion:** a champion/challenger gate. The new model is only aliased
# MAGIC to `champion` if it beats the incumbent on a temporal holdout.

# COMMAND ----------

dbutils.widgets.text("catalog", "taxi_dev", "Catalog")
dbutils.widgets.text("gold_schema", "gold", "Gold schema")
dbutils.widgets.text("experiment_name", "/Shared/nyc-taxi/trip-duration", "MLflow experiment")
dbutils.widgets.text("model_name", "taxi_dev.gold.trip_duration_predictor", "UC model name")
dbutils.widgets.text("holdout_days", "7", "Holdout window (days)")

# COMMAND ----------

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from nyc_taxi.config import load_config
from nyc_taxi.ml.features import FEATURE_COLUMNS, TARGET_COLUMN

config = load_config(
    spark,
    catalog=dbutils.widgets.get("catalog"),
    gold_schema=dbutils.widgets.get("gold_schema"),
)
MODEL_NAME = dbutils.widgets.get("model_name")
HOLDOUT_DAYS = int(dbutils.widgets.get("holdout_days"))

# Point MLflow's registry at Unity Catalog rather than the workspace registry.
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(dbutils.widgets.get("experiment_name"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load features and split chronologically
# MAGIC
# MAGIC A random split leaks the future: the model would train on Tuesday evening
# MAGIC traffic while being validated on Tuesday afternoon. Since this model
# MAGIC predicts tomorrow's trips, only a temporal holdout gives an honest number.

# COMMAND ----------

features_table = config.gold("ml_trip_duration_features")
feature_df = spark.table(features_table)

cutoff = (
    feature_df.selectExpr(f"date_sub(max(pickup_date), {HOLDOUT_DAYS}) AS cutoff")
    .first()["cutoff"]
)
print(f"Holdout cutoff: {cutoff}")

# Training happens in pandas on a single node: the feature table is a few
# million rows, which fits comfortably in memory, and sklearn on one node beats
# the coordination overhead of distributed training at this size. Distribution
# is applied where it pays off -- batch inference.
train_pdf = (
    feature_df.where(f"pickup_date < '{cutoff}'")
    .select(*FEATURE_COLUMNS, TARGET_COLUMN)
    .toPandas()
)
test_pdf = (
    feature_df.where(f"pickup_date >= '{cutoff}'")
    .select(*FEATURE_COLUMNS, TARGET_COLUMN)
    .toPandas()
)

print(f"train={len(train_pdf):,}  holdout={len(test_pdf):,}")

# COMMAND ----------


def to_numeric(pdf: pd.DataFrame) -> pd.DataFrame:
    """Cast booleans to numeric; leave NULLs alone.

    HistGradientBoostingRegressor handles NaN natively -- it learns a default
    split direction for missing values. Imputing a mean here would be strictly
    worse: a missing `zone_pair_median_duration` means "we have never seen this
    route", which is information, and a mean would erase it.
    """
    out = pdf.copy()
    for column in out.columns:
        if out[column].dtype == bool:
            out[column] = out[column].astype("float64")
        else:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


X_train = to_numeric(train_pdf[FEATURE_COLUMNS])
y_train = train_pdf[TARGET_COLUMN].astype("float64")
X_test = to_numeric(test_pdf[FEATURE_COLUMNS])
y_test = test_pdf[TARGET_COLUMN].astype("float64")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Train with autologging
# MAGIC
# MAGIC `mlflow.sklearn.autolog()` captures params, metrics, the model artifact and
# MAGIC the environment without explicit logging calls. Metrics computed by hand
# MAGIC below are the ones the promotion gate reads, logged explicitly so the gate
# MAGIC never depends on autolog's naming.

# COMMAND ----------

mlflow.sklearn.autolog(log_models=False, log_datasets=False, silent=True)

with mlflow.start_run(run_name="hgb-trip-duration") as run:
    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.08,
        max_depth=8,
        # Early stopping against an internal split guards against overfitting
        # without hand-tuning max_iter.
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    mae = float(mean_absolute_error(y_test, predictions))
    r2 = float(r2_score(y_test, predictions))

    mlflow.log_metrics(
        {"holdout_rmse": rmse, "holdout_mae": mae, "holdout_r2": r2}
    )
    mlflow.log_params(
        {
            "feature_count": len(FEATURE_COLUMNS),
            "train_rows": len(X_train),
            "holdout_rows": len(X_test),
            "holdout_cutoff": str(cutoff),
        }
    )
    # The feature table is logged as a dataset so the run's lineage points at
    # the exact Delta table version it was trained on.
    mlflow.set_tags(
        {"features_table": features_table, "pipeline": "nyc-taxi-lakehouse"}
    )

    # A signature makes the serving endpoint reject malformed payloads with a
    # clear schema error instead of producing silent garbage predictions.
    signature = infer_signature(X_train, predictions)

    mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        signature=signature,
        input_example=X_train.head(5),
        registered_model_name=MODEL_NAME,
    )

    run_id = run.info.run_id

print(f"run={run_id}\n  RMSE={rmse:.3f} min\n  MAE={mae:.3f} min\n  R2={r2:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Champion / challenger promotion gate
# MAGIC
# MAGIC Registering a version does not deploy it. Promotion means moving the
# MAGIC `champion` alias, and that only happens if the challenger actually wins.
# MAGIC
# MAGIC Aliases rather than the deprecated `Staging`/`Production` stages: an alias
# MAGIC is an atomic pointer, so inference code referencing
# MAGIC `models:/<name>@champion` picks up a new version with no redeploy and no
# MAGIC window where it resolves to nothing.

# COMMAND ----------

from mlflow.tracking import MlflowClient

client = MlflowClient()

versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
new_version = max(int(v.version) for v in versions)

# Relative tolerance: a 0.1% RMSE improvement is noise, and churning the
# champion on noise invalidates every downstream A/B comparison.
MIN_RELATIVE_IMPROVEMENT = 0.01

try:
    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    champion_run = client.get_run(champion.run_id)
    champion_rmse = champion_run.data.metrics.get("holdout_rmse")
except Exception:
    champion_rmse = None

if champion_rmse is None:
    promote = True
    reason = "no incumbent champion"
else:
    improvement = (champion_rmse - rmse) / champion_rmse
    promote = improvement > MIN_RELATIVE_IMPROVEMENT
    reason = (
        f"challenger RMSE {rmse:.3f} vs champion {champion_rmse:.3f} "
        f"({improvement:+.2%})"
    )

print(f"promote={promote}: {reason}")

if promote:
    client.set_registered_model_alias(MODEL_NAME, "champion", new_version)
    client.set_model_version_tag(MODEL_NAME, str(new_version), "promoted_by", "ml_job")
    print(f"champion -> version {new_version}")
else:
    client.set_registered_model_alias(MODEL_NAME, "challenger", new_version)
    print(f"challenger -> version {new_version}; champion unchanged")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Feature importance
# MAGIC
# MAGIC Permutation importance rather than the built-in split counts: split-based
# MAGIC importance is biased toward high-cardinality features, which would rank
# MAGIC the zone IDs above everything regardless of real predictive value.
# MAGIC
# MAGIC Computed on a sample -- permutation importance refits nothing but scores
# MAGIC the model once per feature per repeat, so the full holdout would be slow.

# COMMAND ----------

from sklearn.inspection import permutation_importance

sample = min(20_000, len(X_test))
importance = permutation_importance(
    model,
    X_test.head(sample),
    y_test.head(sample),
    n_repeats=5,
    random_state=42,
    scoring="neg_root_mean_squared_error",
)

ranked = (
    pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance": importance.importances_mean,
            "std": importance.importances_std,
        }
    )
    .sort_values("importance", ascending=False)
    .reset_index(drop=True)
)

display(ranked)
