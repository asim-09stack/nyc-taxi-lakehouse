# NYC Taxi Lakehouse

An end-to-end Databricks lakehouse: incremental ingest, a medallion Delta
pipeline with enforced data quality, Unity Catalog governance, an MLflow model,
and Asset-Bundle CI/CD across three environments.

Built on the NYC TLC yellow-taxi feed — a dataset messy enough to be honest
about. Roughly 3% of real TLC records have reversed timestamps, zero distances
with positive fares, or unparseable numerics, and handling them is most of what
a production pipeline actually does.

```
                 ┌──────────── Unity Catalog: taxi_<env> ────────────┐
 TLC drop  ──▶   │  bronze          silver            gold           │  ──▶  Databricks SQL
 (Parquet)       │  trips_raw   ▶   trips_clean   ▶   fact_trip      │       MLflow model
   Auto Loader   │              ▶   quarantine    ▶   aggregates     │       (UC registry)
                 │              ▶   dim_zone          ml_features    │
                 └──────────────────────────────────────────────────┘
                   ▲ append-only    ▲ validated        ▲ restatable
```

## What this demonstrates

| Area | Where to look |
|---|---|
| **Auto Loader** — schema evolution, rescued data, checkpointing, file notification | [`src/nyc_taxi/ingest/autoloader.py`](src/nyc_taxi/ingest/autoloader.py) |
| **Delta Live Tables** — streaming tables, materialized views, expectations, `APPLY CHANGES` | [`pipelines/dlt/`](pipelines/dlt/) |
| **Delta Lake** — MERGE, time travel, CDF, liquid clustering, deletion vectors, clones | [`notebooks/03_delta_deep_dive.py`](notebooks/03_delta_deep_dive.py) |
| **SCD Type 2** — declarative *and* hand-written two-pass MERGE | [`src/nyc_taxi/ingest/scd2.py`](src/nyc_taxi/ingest/scd2.py) |
| **Unity Catalog** — catalogs, volumes, grants, row filters, column masks, tags | [`sql/ddl/`](sql/ddl/), [`sql/governance/`](sql/governance/) |
| **Asset Bundles** — dev/staging/prod targets, variables, wheel artifacts | [`databricks.yml`](databricks.yml), [`resources/`](resources/) |
| **Workflows** — task DAG, condition branches, retries, health rules, cost tags | [`resources/job_medallion.yml`](resources/job_medallion.yml) |
| **Data quality** — one rule set driving DLT, a result gate, and tests | [`src/nyc_taxi/quality/`](src/nyc_taxi/quality/) |
| **MLflow** — autologging, UC registry, champion/challenger gate, distributed scoring | [`notebooks/05_mlflow_train_register.py`](notebooks/05_mlflow_train_register.py) |
| **Databricks SQL** — business analytics, DLT event log, system tables | [`sql/analytics/`](sql/analytics/), [`sql/observability/`](sql/observability/) |
| **Testing & CI** — 92 tests on a real Spark session | [`tests/`](tests/), [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |

## Repository layout

```
├── databricks.yml              # Asset Bundle root: targets, variables, artifacts
├── resources/                  # Bundle resources — jobs, pipeline, schemas, model
├── src/nyc_taxi/               # Installable library (built to a wheel)
│   ├── config.py               #   environment resolution: args > Spark conf > defaults
│   ├── schemas.py              #   explicit StructTypes + TLC reference decodes
│   ├── transforms/             #   pure DataFrame -> DataFrame logic
│   ├── quality/                #   expectations + post-load gate
│   ├── ingest/                 #   Auto Loader, SCD2 MERGE
│   ├── ml/                     #   feature engineering with leakage guards
│   └── cli.py                  #   wheel entry points the Workflow calls
├── pipelines/dlt/              # Declarative pipeline (bronze/silver/gold)
├── notebooks/                  # Bootstrap, imperative paths, Delta tour, MLflow
├── sql/                        # UC setup, governance, analytics, observability
├── tests/                      # pytest against a local SparkSession
└── scripts/                    # Dependency-free synthetic data generator
```

The split matters: all business logic lives in `src/` as plain
`DataFrame -> DataFrame` functions, and the notebooks and DLT files only wire
those functions to tables. That is what makes the pipeline unit-testable
without a workspace, and it is the main structural difference between this and
a pile of notebooks.

## Running it

### On Databricks

```bash
brew tap databricks/tap && brew install databricks
databricks auth login --host https://<your-workspace>.cloud.databricks.com
```

Set your workspace host in `databricks.yml` (the `targets.*.workspace.host`
fields are placeholders), then:

```bash
databricks bundle validate -t dev
databricks bundle deploy   -t dev
```

Seed a landing zone and run the pipeline:

```bash
# Run notebooks/00_bootstrap_environment.py once in the workspace: it creates
# the catalog, schemas and volume, then seeds ~200k synthetic trips.
databricks bundle run -t dev taxi_medallion_pipeline
databricks bundle run -t dev taxi_medallion_job
```

Then look at the part most demos skip — what got rejected and why:

```sql
SELECT violation, count(*) AS rows_rejected
FROM taxi_dev.silver.trips_quarantine
LATERAL VIEW explode(dq_violations) v AS violation
GROUP BY violation ORDER BY 2 DESC;
```

### Locally

The test suite runs against a real local SparkSession — no workspace needed.

```bash
make install      # venv + PySpark 3.5.6 / Delta 3.2.1 (matches DBR 15.4 LTS)
make test
make lint
```

PySpark unpacks to roughly **1 GB** including its JARs, and needs **Java 17**
(Spark 3.5 does not fully support Java 21). The `Makefile` sets the
`--add-opens` flags Arrow needs on Java 17.

The data generator has no dependencies at all:

```bash
python3 scripts/generate_sample_data.py --rows 50000 --out local_data
```

It reproduces the real feed's quirks deliberately — a 16× rush-hour demand
curve, cash trips with no recorded tip, and a configurable rate of the seven
defect types the quality rules catch.

## Design decisions

Fuller treatment in [`docs/architecture.md`](docs/architecture.md). The four
that matter most:

**Gold aggregates are materialized views, not streaming tables.** A trip
arriving 30 hours late has to correct its own day's revenue total. An
append-only streaming aggregate structurally cannot do that — it can add to
today but never fix yesterday. That one property decides the table type for
every mart.

**The zone dimension join is point-in-time, not current-row.** Joining on
`is_current = true` is simpler and silently restates history every time a zone
is renamed: last quarter's numbers change, with no error anywhere. The validity
predicate costs an extra condition and prevents the class of bug SCD2 exists
for. Held in place by
`tests/test_enrichment.py::test_point_in_time_join_uses_the_historical_name`.

**Rejected rows go to a quarantine table, never to `/dev/null`.** DLT's
`expect_all_or_drop` removes bad rows from silver; `trips_quarantine` captures
the same rows with their violation list and source file. Without it, "why is
revenue down 2%?" is unanswerable. Severity is graded — a row with an
implausible passenger count but correct financials is still valid revenue, so
it is flagged, not dropped.

**ML features are restricted to what is known at pickup time.** `total_amount`
and `avg_speed_mph` are excellent predictors of trip duration and are both
computed from the finished trip. A model trained on them scores beautifully
offline and cannot be served. The exclusion list is explicit, enforced at
runtime, and tested.

## Data quality

One rule set, defined in
[`src/nyc_taxi/quality/expectations.py`](src/nyc_taxi/quality/expectations.py),
consumed in three places — DLT decorators, the quarantine split, and the tests.
A rule enforced in the pipeline but missing from the tests is the standard way
quality checks silently rot.

| Severity | Action | Example |
|---|---|---|
| `WARN` | metric only, row kept | implausible passenger count |
| `QUARANTINE` | side table | reversed timestamps, zero distance, unknown zone |
| `BLOCKING` | fail the update | NULL surrogate key |

Enforcement happens at three levels: per row (DLT expectations), per result
(the `quality-gate` Workflow task — grain uniqueness, referential integrity,
aggregate reconciliation, volume anomaly), and per commit (pytest).

The most useful single rule is `total_reconciles_to_components`. When the
published total stops equalling the sum of its parts, the TLC has added a
surcharge column the pipeline is not mapping yet — the earliest available
warning of an upstream schema change.

## Testing

92 tests covering the transformation library, the rule definitions, the SCD2
MERGE against real Delta tables, and the ML leakage guards. They run on a local
SparkSession pinned to the same Spark and Delta versions as DBR 15.4 LTS,
because a suite on a different Spark version can pass while the pipeline fails
on the cluster.

The tests worth reading are the ones that pin down a subtle invariant:

- `test_null_components_do_not_collide` — `concat_ws` skips NULLs, so two
  different trips can hash to one key.
- `test_negation_treats_null_as_a_violation` — `NOT(c)` is NULL when `c` is
  NULL, so a bad row passes a naive quarantine filter.
- `test_validity_windows_do_not_overlap` — overlapping SCD2 windows make the
  dimension join match twice and double the revenue.
- `test_shares_sum_to_100_per_partition` — a window over the wrong partition
  gives plausible, wrong percentages.
- `test_trip_count_reconciles_to_fact` — the check no row-level rule can make.

## Notes

Workspace hosts in `databricks.yml` and the storage URI in
`sql/ddl/01_unity_catalog_setup.sql` are placeholders — substitute your own.
The group names in the grant and governance scripts (`data-engineers`,
`analysts-manhattan`, …) assume account-level groups exist.

## License

MIT — see [LICENSE](LICENSE).
