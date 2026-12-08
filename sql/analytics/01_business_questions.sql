-- =============================================================================
-- Databricks SQL -- the questions the warehouse exists to answer
--
-- Written against the gold layer, as an analyst would. Each query is one
-- business question; the comments explain the SQL choice where a naive version
-- would give a plausible but wrong answer.
--
-- Run on a SQL warehouse (Photon). Every one of these should return in seconds
-- against the pre-aggregated marts.
-- =============================================================================

USE CATALOG taxi_prod;
USE SCHEMA gold;

-- -----------------------------------------------------------------------------
-- 1. Which zones generate the most revenue, and is that changing?
--
-- Revenue alone ranks zones by size. The month-over-month column is what makes
-- the result actionable: a large zone declining 15% matters more than a small
-- one growing 3%.
-- -----------------------------------------------------------------------------
WITH monthly AS (
  SELECT
    pickup_borough,
    pickup_zone,
    date_trunc('MONTH', pickup_date) AS month,
    sum(total_revenue)               AS revenue,
    sum(trip_count)                  AS trips
  FROM agg_daily_zone_revenue
  WHERE pickup_date >= add_months(current_date(), -6)
  GROUP BY ALL
)
SELECT
  pickup_borough,
  pickup_zone,
  month,
  round(revenue, 2)                                            AS revenue,
  trips,
  round(revenue / trips, 2)                                    AS revenue_per_trip,
  lag(revenue) OVER (PARTITION BY pickup_zone ORDER BY month)   AS prev_month_revenue,
  round(
    try_divide(
      revenue - lag(revenue) OVER (PARTITION BY pickup_zone ORDER BY month),
      lag(revenue) OVER (PARTITION BY pickup_zone ORDER BY month)
    ) * 100, 1
  )                                                             AS mom_pct
FROM monthly
QUALIFY rank() OVER (PARTITION BY month ORDER BY revenue DESC) <= 20
ORDER BY month DESC, revenue DESC;

-- -----------------------------------------------------------------------------
-- 2. When is demand highest, and where should cars be positioned?
--
-- Averaged across weeks rather than taken from a single day, so one rainstorm
-- does not define the schedule.
-- -----------------------------------------------------------------------------
SELECT
  pickup_borough,
  pickup_hour,
  CASE WHEN dayofweek(pickup_date) IN (1, 7) THEN 'weekend' ELSE 'weekday' END AS day_type,
  round(avg(pickup_count), 1)      AS avg_pickups,
  round(avg(hour_revenue), 2)      AS avg_revenue,
  round(avg(avg_speed_mph), 1)     AS avg_speed_mph
FROM agg_hourly_demand
WHERE pickup_date >= current_date() - INTERVAL 90 DAYS
GROUP BY ALL
ORDER BY pickup_borough, day_type, pickup_hour;

-- -----------------------------------------------------------------------------
-- 3. Does congestion pricing actually slow traffic down?
--
-- Compares average speed inside and outside the congestion zone. Restricted to
-- trips that stay within one borough, because a cross-borough trip spends part
-- of its time outside the zone and would muddy the comparison.
-- -----------------------------------------------------------------------------
SELECT
  CASE WHEN congestion_surcharge > 0 THEN 'congestion zone' ELSE 'outside zone' END AS zone_type,
  is_rush_hour,
  count(*)                                              AS trips,
  round(avg(avg_speed_mph), 2)                          AS avg_speed_mph,
  round(percentile(avg_speed_mph, 0.5), 2)              AS median_speed_mph,
  round(avg(trip_duration_minutes), 2)                  AS avg_duration_min,
  round(avg(trip_distance_miles), 2)                    AS avg_distance_mi
FROM fact_trip
WHERE pickup_date >= current_date() - INTERVAL 30 DAYS
  AND pickup_borough = dropoff_borough
  AND avg_speed_mph BETWEEN 1 AND 60   -- exclude meter artefacts
GROUP BY ALL
ORDER BY zone_type, is_rush_hour;

-- -----------------------------------------------------------------------------
-- 4. What drives tipping?
--
-- Card trips only. Cash tips are handed over and never reach the meter, so
-- including cash would show a near-zero tip rate that reflects data collection,
-- not generosity -- the most common misread of this dataset.
-- -----------------------------------------------------------------------------
SELECT
  trip_category,
  part_of_day,
  count(*)                                            AS trips,
  round(avg(tip_percentage), 2)                       AS avg_tip_pct,
  round(percentile(tip_percentage, 0.5), 2)           AS median_tip_pct,
  round(avg(CASE WHEN tip_amount = 0 THEN 1.0 ELSE 0.0 END) * 100, 2) AS zero_tip_pct,
  round(avg(fare_amount), 2)                          AS avg_fare
FROM fact_trip
WHERE pickup_date >= current_date() - INTERVAL 90 DAYS
  AND payment_type_desc = 'Credit card'
  AND fare_amount > 0
GROUP BY ALL
HAVING count(*) > 100          -- suppress noise from thin slices
ORDER BY avg_tip_pct DESC;

-- -----------------------------------------------------------------------------
-- 5. Airport corridors: the highest-value routes
-- -----------------------------------------------------------------------------
SELECT
  pickup_zone,
  dropoff_zone,
  trip_category,
  count(*)                                    AS trips,
  round(avg(total_amount), 2)                 AS avg_fare,
  round(sum(total_amount), 2)                 AS total_revenue,
  round(avg(trip_duration_minutes), 1)        AS avg_duration_min,
  round(percentile(trip_duration_minutes, 0.95), 1) AS p95_duration_min
FROM fact_trip
WHERE is_airport_trip
  AND pickup_date >= current_date() - INTERVAL 30 DAYS
GROUP BY ALL
HAVING count(*) >= 50
ORDER BY total_revenue DESC
LIMIT 25;

-- -----------------------------------------------------------------------------
-- 6. Cash vs card, and what it costs
--
-- The mix shift matters commercially: card trips tip and cash trips largely do
-- not, so a move toward cash is a direct revenue hit for drivers.
-- -----------------------------------------------------------------------------
SELECT
  date_trunc('MONTH', pickup_date) AS month,
  pickup_borough,
  round(sum(CASE WHEN payment_type_desc = 'Credit card' THEN trip_share_pct END), 1) AS card_share_pct,
  round(sum(CASE WHEN payment_type_desc = 'Cash'        THEN trip_share_pct END), 1) AS cash_share_pct,
  round(avg(CASE WHEN payment_type_desc = 'Credit card' THEN avg_tip_pct END), 2)    AS card_avg_tip_pct
FROM agg_payment_mix
WHERE pickup_date >= add_months(current_date(), -12)
GROUP BY ALL
ORDER BY month DESC, pickup_borough;

-- -----------------------------------------------------------------------------
-- 7. Model performance over time
--
-- Joins predictions back to actuals. mean_bias is the column that matters:
-- rising MAE means less accurate, but a bias drifting from zero means
-- systematically optimistic ETAs, which is what users complain about.
-- -----------------------------------------------------------------------------
SELECT
  pickup_date,
  model_version,
  count(*)                                                            AS scored,
  round(avg(abs(predicted_duration_minutes - trip_duration_minutes)), 3) AS mae,
  round(avg(predicted_duration_minutes - trip_duration_minutes), 3)      AS mean_bias,
  round(percentile(abs(predicted_duration_minutes - trip_duration_minutes), 0.95), 3) AS p95_abs_error
FROM trip_duration_predictions
WHERE trip_duration_minutes IS NOT NULL
  AND pickup_date >= current_date() - INTERVAL 30 DAYS
GROUP BY ALL
ORDER BY pickup_date DESC;
