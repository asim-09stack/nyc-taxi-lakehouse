-- =============================================================================
-- Unity Catalog bootstrap
--
-- Run once per environment, as a metastore admin. The Asset Bundle manages the
-- schemas and the volume (resources/schemas.yml); this script covers what the
-- bundle cannot: the catalog itself, external locations, and the grant model.
--
-- Three-level namespace throughout: catalog.schema.table. One catalog per
-- environment means dev can never accidentally write to a prod table -- the
-- name simply does not resolve.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- Catalogs: one per environment, not one per team.
-- Environment isolation is the boundary that matters, because it is the one
-- where a mistake is unrecoverable.
-- -----------------------------------------------------------------------------
CREATE CATALOG IF NOT EXISTS taxi_dev
  COMMENT 'NYC taxi lakehouse -- development. Freely writable by engineers.';

CREATE CATALOG IF NOT EXISTS taxi_staging
  COMMENT 'NYC taxi lakehouse -- staging. Written only by CI service principal.';

CREATE CATALOG IF NOT EXISTS taxi_prod
  COMMENT 'NYC taxi lakehouse -- production. Written only by the job service principal.';

-- -----------------------------------------------------------------------------
-- External location (cloud storage), reached through a storage credential.
--
-- This is the core UC access pattern: nobody handles storage keys. The
-- credential is registered once by an admin, the external location points at a
-- path, and grants on the location control who may read it. A user with
-- READ FILES cannot exfiltrate the underlying credential.
-- -----------------------------------------------------------------------------
CREATE EXTERNAL LOCATION IF NOT EXISTS tlc_raw_landing
  URL 'abfss://landing@taxidatalake.dfs.core.windows.net/tlc'
  WITH (STORAGE CREDENTIAL taxi_lake_credential)
  COMMENT 'Upstream NYC TLC drop zone. Read-only to the platform.';

-- -----------------------------------------------------------------------------
-- Schemas and the managed volume.
-- Repeated here so this script alone can bootstrap a workspace; the bundle
-- declares the same objects so that a normal deploy is self-contained.
-- -----------------------------------------------------------------------------
USE CATALOG taxi_prod;

CREATE SCHEMA IF NOT EXISTS bronze COMMENT 'Raw, immutable, append-only.';
CREATE SCHEMA IF NOT EXISTS silver COMMENT 'Cleansed, conformed, validated.';
CREATE SCHEMA IF NOT EXISTS gold   COMMENT 'Business-facing marts and ML features.';

-- A managed volume holds non-tabular files (incoming Parquet, checkpoints)
-- under UC governance. Before volumes this lived on DBFS with no access
-- control at all.
CREATE VOLUME IF NOT EXISTS bronze.landing
  COMMENT 'Auto Loader source directory and streaming checkpoints.';

-- =============================================================================
-- Grants
--
-- Principle: grant to groups, never to users. A user-level grant becomes an
-- orphaned permission the moment someone changes team, and nobody audits it.
-- =============================================================================

-- Engineers own dev outright.
GRANT ALL PRIVILEGES ON CATALOG taxi_dev TO `data-engineers`;

-- In production, engineers read but do not write. Writes come from the job's
-- service principal, so every production change has a pipeline behind it.
GRANT USE CATALOG ON CATALOG taxi_prod TO `data-engineers`;
GRANT USE SCHEMA, SELECT ON SCHEMA taxi_prod.bronze TO `data-engineers`;
GRANT USE SCHEMA, SELECT ON SCHEMA taxi_prod.silver TO `data-engineers`;
GRANT USE SCHEMA, SELECT ON SCHEMA taxi_prod.gold   TO `data-engineers`;

-- Analysts see gold only. Bronze and silver are not hidden for secrecy -- they
-- are hidden because querying them yields wrong answers (quarantined rows,
-- un-deduplicated redeliveries), and an analyst has no way to know that.
GRANT USE CATALOG ON CATALOG taxi_prod TO `data-analysts`;
GRANT USE SCHEMA, SELECT ON SCHEMA taxi_prod.gold TO `data-analysts`;

-- Data scientists additionally need silver for feature exploration, and the
-- ability to create their own tables in a sandbox schema.
GRANT USE CATALOG ON CATALOG taxi_prod TO `data-scientists`;
GRANT USE SCHEMA, SELECT ON SCHEMA taxi_prod.silver TO `data-scientists`;
GRANT USE SCHEMA, SELECT ON SCHEMA taxi_prod.gold   TO `data-scientists`;
CREATE SCHEMA IF NOT EXISTS taxi_prod.sandbox
  COMMENT 'Data science scratch space. Not backed up, not production.';
GRANT ALL PRIVILEGES ON SCHEMA taxi_prod.sandbox TO `data-scientists`;

-- The pipeline identity. Service principal, not a person: the pipeline must
-- keep running when people leave.
GRANT USE CATALOG ON CATALOG taxi_prod TO `taxi-pipeline-sp`;
GRANT ALL PRIVILEGES ON SCHEMA taxi_prod.bronze TO `taxi-pipeline-sp`;
GRANT ALL PRIVILEGES ON SCHEMA taxi_prod.silver TO `taxi-pipeline-sp`;
GRANT ALL PRIVILEGES ON SCHEMA taxi_prod.gold   TO `taxi-pipeline-sp`;
GRANT READ FILES ON EXTERNAL LOCATION tlc_raw_landing TO `taxi-pipeline-sp`;

-- =============================================================================
-- Tags: classification that travels with the data.
--
-- Tags are queryable from system.information_schema, so "where does PII live?"
-- becomes a SQL question rather than a spreadsheet nobody has updated.
-- =============================================================================
ALTER CATALOG taxi_prod SET TAGS ('environment' = 'production', 'domain' = 'mobility');

ALTER SCHEMA taxi_prod.bronze SET TAGS ('layer' = 'bronze', 'retention_days' = '730');
ALTER SCHEMA taxi_prod.silver SET TAGS ('layer' = 'silver', 'retention_days' = '1095');
ALTER SCHEMA taxi_prod.gold   SET TAGS ('layer' = 'gold',   'retention_days' = '2555');
