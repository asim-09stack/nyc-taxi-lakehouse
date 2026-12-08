-- =============================================================================
-- Fine-grained access control: row filters and column masks
--
-- The point of both is that one physical table serves every audience. The
-- alternative -- a filtered copy per team -- means N copies drifting apart, N
-- pipelines to maintain, and a governance story that depends on nobody querying
-- the original.
--
-- Filters and masks are enforced by the engine, so they apply identically to a
-- SQL warehouse query, a notebook, a JDBC client, and a Power BI extract.
-- There is no path around them.
-- =============================================================================

USE CATALOG taxi_prod;

-- -----------------------------------------------------------------------------
-- Row filter: borough-level data ownership
--
-- Regional analysts see their own borough; platform roles see everything. A UDF
-- returning a boolean, applied to the table -- so the predicate cannot be
-- forgotten by a query author.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION gold.borough_row_filter(borough STRING)
RETURN
  -- Unrestricted roles short-circuit before the mapping lookup.
  is_account_group_member('data-platform-admins')
  OR is_account_group_member('data-engineers')
  -- Everyone else is matched against the entitlement mapping table.
  OR EXISTS (
       SELECT 1
       FROM gold.analyst_borough_entitlement e
       WHERE e.borough = borough
         AND is_account_group_member(e.group_name)
     );

-- The mapping that drives the filter. A table rather than a hardcoded CASE, so
-- onboarding a region is an INSERT and not a deploy.
CREATE TABLE IF NOT EXISTS gold.analyst_borough_entitlement (
  borough    STRING NOT NULL COMMENT 'Borough name as it appears in dim_zone.',
  group_name STRING NOT NULL COMMENT 'Account group granted access to it.'
)
COMMENT 'Drives the borough row filter on gold.fact_trip.';

INSERT INTO gold.analyst_borough_entitlement VALUES
  ('Manhattan',     'analysts-manhattan'),
  ('Brooklyn',      'analysts-brooklyn'),
  ('Queens',        'analysts-queens'),
  ('Bronx',         'analysts-bronx'),
  ('Staten Island', 'analysts-staten-island');

ALTER TABLE gold.fact_trip
  SET ROW FILTER gold.borough_row_filter ON (pickup_borough);

-- -----------------------------------------------------------------------------
-- Column mask: tip amount as a privacy-sensitive measure
--
-- Individual tipping behaviour is personally revealing at trip grain, and
-- analysts do not need it there -- they need aggregates, which the gold marts
-- already publish. The mask gives them the column without the detail.
--
-- NULL rather than 0: a zero would be silently averaged into tip statistics and
-- understate them, whereas NULL is excluded from avg() and visibly absent.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION gold.mask_tip_amount(tip DOUBLE)
RETURN CASE
         WHEN is_account_group_member('data-platform-admins') THEN tip
         WHEN is_account_group_member('data-engineers')       THEN tip
         WHEN is_account_group_member('data-scientists')      THEN tip
         ELSE NULL
       END;

ALTER TABLE gold.fact_trip
  ALTER COLUMN tip_amount SET MASK gold.mask_tip_amount;

-- -----------------------------------------------------------------------------
-- Column mask: coarsen rather than hide
--
-- Exact pickup timestamps let you re-identify an individual's movements when
-- combined with any external knowledge. Truncating to the hour preserves every
-- demand-pattern analysis the dashboards perform while removing the precision
-- that makes re-identification feasible.
--
-- This is the more useful kind of mask: it keeps the column analytically
-- valuable instead of making it unusable.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION gold.coarsen_pickup_ts(ts TIMESTAMP)
RETURN CASE
         WHEN is_account_group_member('data-platform-admins') THEN ts
         WHEN is_account_group_member('data-engineers')       THEN ts
         ELSE date_trunc('HOUR', ts)
       END;

ALTER TABLE gold.fact_trip
  ALTER COLUMN pickup_ts SET MASK gold.coarsen_pickup_ts;

-- -----------------------------------------------------------------------------
-- Verification
--
-- A governance rule nobody checks is a governance rule nobody has. Run these as
-- a restricted user and confirm the behaviour is what was intended -- not just
-- that the ALTER statements succeeded.
-- -----------------------------------------------------------------------------

-- Every policy currently attached:
-- SELECT * FROM system.information_schema.row_filters;
-- SELECT * FROM system.information_schema.column_masks;

-- Expected as an unprivileged analyst:
--   SELECT DISTINCT pickup_borough FROM gold.fact_trip;   -- only their borough
--   SELECT tip_amount FROM gold.fact_trip LIMIT 1;        -- NULL
--   SELECT pickup_ts  FROM gold.fact_trip LIMIT 1;        -- truncated to the hour

-- -----------------------------------------------------------------------------
-- Removal, for reference. Worth knowing before you need it in a hurry:
-- a mask on a column blocks some schema operations until it is dropped.
-- -----------------------------------------------------------------------------
-- ALTER TABLE gold.fact_trip DROP ROW FILTER;
-- ALTER TABLE gold.fact_trip ALTER COLUMN tip_amount DROP MASK;
