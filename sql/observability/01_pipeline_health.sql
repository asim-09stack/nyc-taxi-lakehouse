-- =============================================================================
-- Observability: DLT event log, system tables, data quality trends
--
-- A pipeline you cannot observe is a pipeline you cannot operate. These queries
-- are the difference between "the job is green" and "the job is correct".
--
-- Three sources:
--   * the DLT event log      -- expectation metrics, flow progress, failures
--   * system.billing.usage   -- what the pipeline costs, by tag
--   * system.access.audit    -- who read what
-- =============================================================================

USE CATALOG taxi_prod;

-- -----------------------------------------------------------------------------
-- 1. Data quality over time, from the DLT event log
--
-- Every @dlt.expect writes a pass/fail count per update. That turns data
-- quality into a time series: a rule failing 0.1% of rows forever is normal,
-- and the same rule jumping to 5% is an incident. A point-in-time check cannot
-- tell those apart.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW gold.v_dlt_expectation_history AS
WITH flow_progress AS (
  SELECT
    timestamp,
    origin.flow_name            AS flow_name,
    origin.update_id            AS update_id,
    from_json(
      details:flow_progress.data_quality,
      'expectations ARRAY<STRUCT<name: STRING, dataset: STRING,
                                 passed_records: BIGINT, failed_records: BIGINT>>'
    )                            AS dq
  FROM event_log(TABLE(silver.trips_clean))
  WHERE event_type = 'flow_progress'
    AND details:flow_progress.data_quality IS NOT NULL
)
SELECT
  date(timestamp)                  AS event_date,
  flow_name,
  expectation.name                 AS expectation_name,
  expectation.dataset              AS dataset,
  sum(expectation.passed_records)  AS passed_records,
  sum(expectation.failed_records)  AS failed_records,
  round(
    try_divide(
      sum(expectation.failed_records),
      sum(expectation.passed_records) + sum(expectation.failed_records)
    ) * 100, 4
  )                                AS failure_pct
FROM flow_progress
LATERAL VIEW explode(dq.expectations) t AS expectation
GROUP BY ALL;

-- Rules whose failure rate is climbing: compares the last 7 days against the
-- preceding 21. A rule that was always noisy is uninteresting; a rule that has
-- changed is the signal.
SELECT
  expectation_name,
  round(avg(CASE WHEN event_date >= current_date() - 7  THEN failure_pct END), 4) AS last_7d_pct,
  round(avg(CASE WHEN event_date <  current_date() - 7  THEN failure_pct END), 4) AS prior_21d_pct
FROM gold.v_dlt_expectation_history
WHERE event_date >= current_date() - 28
GROUP BY expectation_name
HAVING last_7d_pct > prior_21d_pct * 1.5
   AND last_7d_pct > 0.01
ORDER BY last_7d_pct DESC;

-- -----------------------------------------------------------------------------
-- 2. Quarantine triage
--
-- Grouping by source file is what makes a bad upstream delivery obvious: one
-- file accounting for most of the day's rejections is a delivery problem, while
-- rejections spread evenly across files is a logic problem.
-- -----------------------------------------------------------------------------
SELECT
  _quarantine_date,
  _source_file,
  violation                      AS failed_rule,
  count(*)                       AS rows_rejected
FROM silver.trips_quarantine
LATERAL VIEW explode(dq_violations) v AS violation
WHERE _quarantine_date >= current_date() - INTERVAL 7 DAYS
GROUP BY ALL
ORDER BY _quarantine_date DESC, rows_rejected DESC
LIMIT 100;

-- Quarantine rate relative to total volume. The absolute count is misleading --
-- 10,000 rejections out of 50 million is healthy, and out of 60,000 is not.
SELECT
  q._quarantine_date                                  AS day,
  q.rejected,
  c.accepted,
  round(try_divide(q.rejected, q.rejected + c.accepted) * 100, 3) AS quarantine_pct
FROM (
  SELECT _quarantine_date, count(*) AS rejected
  FROM silver.trips_quarantine
  WHERE _quarantine_date >= current_date() - INTERVAL 30 DAYS
  GROUP BY _quarantine_date
) q
FULL OUTER JOIN (
  SELECT pickup_date, count(*) AS accepted
  FROM gold.fact_trip
  WHERE pickup_date >= current_date() - INTERVAL 30 DAYS
  GROUP BY pickup_date
) c ON q._quarantine_date = c.pickup_date
ORDER BY day DESC;

-- -----------------------------------------------------------------------------
-- 3. Freshness
--
-- The check that catches a silently stopped feed. A job can succeed every hour
-- while ingesting nothing, and nothing else in this file would notice.
-- -----------------------------------------------------------------------------
SELECT
  'bronze.trips_raw'  AS table_name,
  max(_ingested_at)   AS last_write,
  timestampdiff(MINUTE, max(_ingested_at), current_timestamp()) AS minutes_stale
FROM bronze.trips_raw
UNION ALL
SELECT
  'gold.fact_trip',
  max(pickup_ts),
  timestampdiff(MINUTE, max(pickup_ts), current_timestamp())
FROM gold.fact_trip;

-- -----------------------------------------------------------------------------
-- 4. Cost attribution, from system.billing.usage
--
-- This is why the job and cluster definitions carry custom_tags. Without them
-- the bill is one undifferentiated number and no team can be asked about it.
-- -----------------------------------------------------------------------------
SELECT
  usage_date,
  sku_name,
  custom_tags['project']     AS project,
  custom_tags['cost_center'] AS cost_center,
  round(sum(usage_quantity), 2) AS dbus
FROM system.billing.usage
WHERE usage_date >= current_date() - INTERVAL 30 DAYS
  AND custom_tags['project'] = 'nyc-taxi-lakehouse'
GROUP BY ALL
ORDER BY usage_date DESC, dbus DESC;

-- -----------------------------------------------------------------------------
-- 5. Table growth and small-file health
--
-- Average file size is the number that predicts a slow quarter. Delta targets
-- ~128MB-1GB; an average in single-digit megabytes means queries are paying
-- metadata overhead rather than reading data, and OPTIMIZE is overdue.
-- -----------------------------------------------------------------------------
-- DESCRIBE DETAIL gold.fact_trip;
SELECT
  table_catalog,
  table_schema,
  table_name,
  last_altered
FROM system.information_schema.tables
WHERE table_catalog = 'taxi_prod'
  AND table_schema IN ('bronze', 'silver', 'gold')
ORDER BY last_altered DESC;

-- -----------------------------------------------------------------------------
-- 6. Access audit
--
-- Who is reading the governed tables. Useful for the obvious security reason,
-- and for the less obvious one: a gold table nobody has queried in 90 days is a
-- maintenance cost with no consumer, and should be retired.
-- -----------------------------------------------------------------------------
SELECT
  event_date,
  user_identity.email        AS principal,
  request_params.full_name_arg AS table_accessed,
  count(*)                   AS access_count
FROM system.access.audit
WHERE event_date >= current_date() - INTERVAL 30 DAYS
  AND service_name = 'unityCatalog'
  AND action_name  = 'getTable'
  AND request_params.full_name_arg LIKE 'taxi_prod.gold.%'
GROUP BY ALL
ORDER BY access_count DESC
LIMIT 50;
