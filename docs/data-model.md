# Data model

## Grain, stated explicitly

Most warehouse bugs are grain bugs. A join that fans out, or a `GROUP BY`
missing a key, produces numbers that look plausible and are wrong — with no
error anywhere. So every table's grain is written down, and the quality gate
asserts on it.

| Table | Grain | Load pattern |
|---|---|---|
| `bronze.trips_raw` | one row per source record, per delivery | append |
| `silver.trips_clean` | one row per trip | append (deduped) |
| `silver.trips_quarantine` | one row per rejected record | append |
| `silver.dim_zone` | one row per zone **per validity window** | SCD2 merge |
| `gold.fact_trip` | one row per trip | append |
| `gold.agg_daily_zone_revenue` | date × pickup zone | full recompute |
| `gold.agg_hourly_demand` | date × hour × zone | full recompute |
| `gold.agg_payment_mix` | date × borough × payment method | full recompute |
| `gold.trip_duration_predictions` | one row per scored trip | merge |

Note `dim_zone`: the grain is **not** one row per zone. It is one row per zone
per validity window, which is why `COUNT(*)` on it is not the number of zones
and why the point-in-time join needs the validity predicate.

## Trip surrogate key

The TLC feed has no trip identifier. The key is a SHA-256 hash over the
business key:

```
vendor_id | pickup_ts | dropoff_ts | pickup_location_id | dropoff_location_id | total_amount
```

Deterministic by design — reprocessing the same source file must MERGE onto the
existing rows rather than duplicate them. `monotonically_increasing_id()` or a
UUID would make reprocessing produce a second copy of everything.

NULL components are coalesced to a sentinel (`~`) **before** hashing, because
`concat_ws` skips NULLs. Without that, `(1, NULL, 'b')` and `(1, 'b', NULL)`
would produce the same key and silently collapse into one trip.

## Column dictionary — `gold.fact_trip`

### Keys and time

| Column | Type | Notes |
|---|---|---|
| `trip_key` | string | SHA-256 surrogate key. Unique; asserted by the quality gate |
| `pickup_date` | date | Clustering key; the partition analysts filter on |
| `pickup_ts` | timestamp | **Column-masked**: truncated to the hour for non-privileged roles |
| `dropoff_ts` | timestamp | |
| `pickup_hour` | int | 0–23 |
| `pickup_day_of_week` | int | Spark convention: 1 = Sunday … 7 = Saturday |
| `is_weekend` | boolean | Saturday or Sunday |
| `is_rush_hour` | boolean | Weekdays 07–09 and 16–19. Excludes weekends by design — rush hour is a commuter pattern |
| `part_of_day` | string | `morning` / `afternoon` / `evening` / `night` |

### Dimensions

| Column | Type | Notes |
|---|---|---|
| `vendor_id`, `vendor_name` | int, string | Decoded from the TLC data dictionary |
| `pickup_location_id`, `dropoff_location_id` | int | TLC zone IDs, 1–265 |
| `pickup_borough`, `pickup_zone` | string | Resolved **as of the trip date**, not as of now |
| `dropoff_borough`, `dropoff_zone` | string | Same |
| `borough_corridor` | string | `"Manhattan -> Queens"`. NULL boroughs render as `Unknown` rather than disappearing |
| `trip_category` | string | `airport_departure` / `airport_arrival` / `airport_transfer` / `intra_zone` / `city` |
| `is_airport_trip` | boolean | Zone 132 (JFK), 138 (LGA) or 1 (EWR) at either end |
| `rate_code_id`, `rate_code_desc` | int, string | Flat JFK rate, negotiated fares, etc. |
| `payment_type_id`, `payment_type_desc` | int, string | **Read the caveat below** |

### Measures

| Column | Type | Notes |
|---|---|---|
| `trip_distance_miles` | double | Metered road distance, not straight-line |
| `trip_duration_minutes` | double | Derived in silver so every consumer agrees |
| `avg_speed_mph` | double | NULL (not Infinity) when duration is zero |
| `fare_amount` | double | Metered fare, before extras |
| `tip_amount` | double | **Column-masked** for non-privileged roles |
| `tip_percentage` | double | Against `fare_amount`, **not** `total_amount` |
| `tolls_amount`, `congestion_surcharge`, `airport_fee` | double | |
| `total_amount` | double | Should equal the sum of components ±0.02 |

## Three traps in this dataset

Anyone analysing NYC taxi data hits these. They are handled in the pipeline and
documented in the SQL comments, but they are worth stating plainly.

### 1. Cash tips do not exist in the data

Cash tips are handed to the driver and never reach the meter. They are recorded
as `0.00`.

Any tip analysis that does not filter to `payment_type_desc = 'Credit card'`
will report a tip rate roughly 30% below reality and conclude that New Yorkers
are stingy. The finding would be about data collection, not behaviour.

### 2. Tip percentage is against fare, not total

Nobody tips on tolls, the MTA tax, or the congestion surcharge. Computing
`tip / total_amount` understates the real tipping rate and makes airport trips
(high tolls) look like bad tippers when they are not.

### 3. Zero distance with a positive fare is common

GPS dropouts and meter resets. These are not rounding — they are a genuine
population of records that would otherwise sit in the denominator of every
dollars-per-mile calculation and produce infinities.

Quarantined by the `plausible_distance` rule.

## Reference decodes

Carried in `src/nyc_taxi/schemas.py` rather than loaded from a file, because the
TLC publishes these in a PDF data dictionary, not as data. Keeping them in
version control means a change is reviewed in a pull request, and a mislabelled
code is caught by a unit test rather than by a confused analyst.

**Vendors:** 1 Creative Mobile Technologies · 2 Curb Mobility · 6 Myle
Technologies · 7 Helix

**Rate codes:** 1 Standard · 2 JFK (flat) · 3 Newark · 4 Nassau/Westchester ·
5 Negotiated · 6 Group ride · 99 Unknown

**Payment types:** 0 Flex Fare · 1 Credit card · 2 Cash · 3 No charge ·
4 Dispute · 5 Unknown · 6 Voided

An unmapped code decodes to the literal `'Unknown'`, never NULL. A NULL
dimension attribute silently drops the row from any inner-joined report; a
literal keeps it countable.

## ML feature contract

`gold.ml_trip_duration_features` — target is `trip_duration_minutes`.

Every feature must be knowable **at pickup time**. That constraint is the whole
design, and it is the one most easily got wrong: `total_amount`, `tip_amount`
and `avg_speed_mph` are all strong predictors and all computed from the finished
trip. Training on them yields an excellent offline score and a model that cannot
be served.

`LEAKAGE_COLUMNS` in `src/nyc_taxi/ml/features.py` names them explicitly,
`build_training_set` raises if one appears, and
`tests/test_ml_features.py::TestLeakageGuards` proves the guard fires.

The strongest legitimate feature is `zone_pair_median_duration` — the historical
median for that origin/destination pair. Pairs with fewer than 20 observations
are left NULL rather than given a noisy median; gradient boosting handles NULL
natively, and a median over three trips is worse than no feature at all.

Train/test split is **chronological**, never random. A random split trains on
Tuesday evening traffic while validating on Tuesday afternoon. Since the model
predicts tomorrow's trips, only a temporal holdout gives an honest score.
