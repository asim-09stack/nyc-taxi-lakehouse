# Architecture

## Data flow

```mermaid
flowchart TD
    subgraph SRC["Source"]
        TLC["NYC TLC monthly drop<br/>Parquet + zone lookup CSV"]
    end

    subgraph UC["Unity Catalog · taxi_&lt;env&gt;"]
        subgraph B["bronze"]
            VOL["Volume: landing<br/><i>Auto Loader source + checkpoints</i>"]
            RAW["trips_raw<br/><i>streaming table, append-only</i>"]
            ZRAW["zones_raw"]
        end

        subgraph S["silver"]
            TYPED["trips_typed<br/><i>view: cast + derive</i>"]
            CLEAN["trips_clean<br/><i>deduped, validated, enriched</i>"]
            QUAR["trips_quarantine<br/><i>rejected rows + reasons</i>"]
            DIMZ["dim_zone<br/><i>SCD2 via APPLY CHANGES</i>"]
        end

        subgraph G["gold"]
            FACT["fact_trip"]
            AGG1["agg_daily_zone_revenue"]
            AGG2["agg_hourly_demand"]
            AGG3["agg_payment_mix"]
            FEAT["ml_trip_duration_features"]
            PRED["trip_duration_predictions"]
        end
    end

    subgraph CONSUME["Consumers"]
        DBSQL["Databricks SQL<br/>dashboards"]
        MODEL["MLflow model<br/><i>UC registry</i>"]
    end

    TLC -->|cloudFiles| VOL
    VOL --> RAW
    VOL --> ZRAW
    RAW --> TYPED
    TYPED --> CLEAN
    TYPED --> QUAR
    ZRAW --> DIMZ
    DIMZ -->|point-in-time join| CLEAN
    CLEAN --> FACT
    FACT --> AGG1
    FACT --> AGG2
    FACT --> AGG3
    FACT --> FEAT
    FEAT --> MODEL
    MODEL -->|spark_udf| PRED
    AGG1 --> DBSQL
    AGG2 --> DBSQL
    AGG3 --> DBSQL
    PRED --> DBSQL
```

## Why the medallion layers exist

The three layers are not ceremony. Each one exists because collapsing it into
its neighbour causes a specific, recurring failure.

### Bronze — land everything, change nothing

Append-only, no filtering, no type coercion. Every row carries
`_source_file`, `_ingested_at` and `_rescued_data`.

**Why not clean on ingest?** Because business logic is wrong sometimes. When a
cleansing rule turns out to be too aggressive three months later, bronze still
holds the original bytes and silver can be rebuilt from them. A pipeline that
cleans during ingest has discarded the evidence, and the only recovery is
re-requesting the data from upstream — which, for a monthly public dataset, may
not be possible at all.

Partitioned by **ingest** date, not pickup date. Bronze is an arrival log, so
"reprocess everything that landed yesterday" should be a partition prune.

### Silver — make it trustworthy

Typed, deduplicated, validated, enriched. This is the contract downstream
consumers code against.

Three things happen here that cannot happen anywhere else:

1. **Deduplication.** The TLC redelivers files. Without a deterministic
   surrogate key and a dedup step, a redelivery double-counts revenue.
2. **Quarantine.** Rows failing a rule go to `trips_quarantine` with the list of
   rules they failed and the file they came from — not to `/dev/null`.
3. **Point-in-time dimension resolution.** See below.

### Gold — make it fast and unambiguous

Star schema plus pre-aggregated marts. A dashboard query touches thousands of
rows instead of hundreds of millions.

The second purpose is semantic: computing `avg_trip_duration` once in gold is
what stops three teams from publishing three different numbers for it.

## Decisions worth defending

### Streaming tables vs materialized views

| Layer | Type | Why |
|---|---|---|
| bronze, silver | Streaming table | Append-only; incremental processing is correct and cheap |
| gold aggregates | Materialized view | **Must be restatable.** A trip arriving 30 hours late has to correct its own day's revenue total |

An append-only streaming aggregate cannot fix yesterday's number. That single
property decides the table type for every gold mart.

### SCD2, and why the join predicate matters

`dim_zone` keeps full history. The enrichment join is *point-in-time*:

```sql
ON  trips.pickup_location_id = dim.location_id
AND trips.pickup_ts >= dim.valid_from
AND trips.pickup_ts <  dim.valid_to
```

Joining on `is_current = true` instead would be simpler and wrong: every time
the TLC renames a zone, all historical reports would silently restate
themselves. Last quarter's board deck would stop reconciling, with no error
anywhere. That is the bug SCD2 exists to prevent, so the extra predicate earns
its cost.

`tests/test_enrichment.py::test_point_in_time_join_uses_the_historical_name`
is the test that holds this in place.

### Liquid clustering over partitioning

Partitioning by `pickup_date` creates ~365 directories a year, and the columns
analysts actually filter on — `pickup_location_id`, `dropoff_location_id` — are
too high-cardinality to be partition keys at all.

Liquid clustering handles both, is maintained incrementally by `OPTIMIZE`, and
the keys can be changed later with `ALTER TABLE ... CLUSTER BY` without
rewriting history. Z-ORDER, by contrast, re-sorts the whole table on every
`OPTIMIZE`, which makes the initial column choice effectively permanent.

### Training on one node, inference across the cluster

The feature table is a few million rows — it fits in memory, and sklearn on a
single node beats the coordination overhead of distributed training at that
size. The ML job's cluster is therefore `num_workers: 0`.

Inference is the opposite: row count grows without bound and scoring is
embarrassingly parallel, so `mlflow.pyfunc.spark_udf` broadcasts the model and
scores across executors. Collecting to the driver to score in pandas is the
most common way a working model becomes unshippable.

### Two SCD2 implementations, on purpose

`APPLY CHANGES INTO` (in `pipelines/dlt/silver_dimensions.py`) is what you
should use inside a DLT pipeline. The hand-written two-pass MERGE (in
`src/nyc_taxi/ingest/scd2.py`) is what you need for any dimension maintained
outside one — which in practice is most of them.

The manual version is also where the subtlety lives: Delta MERGE permits at
most one action per matched row, so closing the old version and inserting the
new one cannot be a single statement. Getting that wrong produces a dimension
that looks fine and quietly stops recording history.

## Quality: three enforcement points

| Point | Mechanism | Catches |
|---|---|---|
| Row level | `@dlt.expect_*` | Malformed individual rows |
| Result level | `quality-gate` Workflow task | Grain duplication, orphan keys, aggregate drift, volume anomalies |
| Code level | pytest | Logic regressions, before deploy |

The rules themselves are defined **once**, in
`src/nyc_taxi/quality/expectations.py`, and consumed by all three. The common
failure in a lakehouse project is a rule enforced in the pipeline but absent
from the tests, so nobody notices when a refactor drops it.

Severity decides the response:

- **WARN** — record a metric, keep the row. A soft-attribute violation on a row
  with correct financials should not remove revenue from reporting.
- **QUARANTINE** — route to the side table. Recoverable, investigable.
- **BLOCKING** — fail the update. Reserved for a broken surrogate key, because
  the MERGE cannot be trusted and the published table would be corrupt.

The highest-value rule in the set is `total_reconciles_to_components`: when the
published total stops equalling the sum of its parts, the TLC has added a
surcharge column the pipeline is not mapping. It is the earliest possible
warning of an upstream schema change.

## Environments

One catalog per environment — `taxi_dev`, `taxi_staging`, `taxi_prod`. The
isolation is namespace-level, so a dev job physically cannot resolve a prod
table name.

| | dev | staging | prod |
|---|---|---|---|
| Bundle mode | `development` | `production` | `production` |
| Runs as | the engineer | CI service principal | job service principal |
| Writes by | anyone in `data-engineers` | CI only | the job only |
| Schedule | paused | paused | hourly |

`mode: development` prefixes every resource with the deploying user's name and
pauses schedules, so two engineers never collide in one workspace.

Production `run_as` is a service principal, never a person — the pipeline has to
keep running when people change teams.
