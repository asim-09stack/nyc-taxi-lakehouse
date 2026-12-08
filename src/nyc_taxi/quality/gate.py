"""Post-load quality gate.

DLT expectations validate rows as they flow. This gate validates the *published
result* -- the properties that can only be checked after everything has landed:
grain uniqueness, referential integrity, freshness, and whether today's volume
is plausible against recent history.

It runs as its own Workflow task after the pipeline so that a gate failure is a
visible red task, not a warning buried in a notebook's output.
"""

from __future__ import annotations

from dataclasses import dataclass

from pyspark.sql import SparkSession

from nyc_taxi.config import LakehouseConfig


class QualityGateError(AssertionError):
    """Raised when a blocking check fails, failing the Workflow task."""


@dataclass(frozen=True)
class GateCheck:
    """One assertion against the published tables.

    ``query`` must return a single row with a single numeric column. ``expected``
    is the value it has to equal; anything else is a failure. Phrasing every
    check as "this count must be zero" keeps the failure message interpretable
    without reading the SQL.
    """

    name: str
    query: str
    expected: int
    blocking: bool
    description: str


def build_checks(config: LakehouseConfig, run_date: str) -> list[GateCheck]:
    """The checks applied to gold after each load."""
    fact = config.gold("fact_trip")
    daily = config.gold("agg_daily_zone_revenue")
    dim_zone = config.silver("dim_zone")

    return [
        GateCheck(
            name="fact_grain_is_unique",
            query=f"""
                SELECT count(*) AS violations FROM (
                    SELECT trip_key FROM {fact}
                    WHERE pickup_date = DATE('{run_date}')
                    GROUP BY trip_key HAVING count(*) > 1
                )
            """,
            expected=0,
            blocking=True,
            description=(
                "trip_key must be unique in the fact table. A duplicate means "
                "the MERGE matched on a non-unique key or a dimension join "
                "fanned out, and every revenue figure downstream is inflated."
            ),
        ),
        GateCheck(
            name="no_orphan_pickup_zones",
            query=f"""
                SELECT count(*) AS violations
                FROM {fact} f
                LEFT ANTI JOIN {dim_zone} d
                  ON f.pickup_location_id = d.location_id
                WHERE f.pickup_date = DATE('{run_date}')
            """,
            expected=0,
            blocking=True,
            description=(
                "Referential integrity against the zone dimension. Orphans "
                "disappear from any inner-joined dashboard, so revenue quietly "
                "goes missing rather than failing loudly."
            ),
        ),
        GateCheck(
            name="fact_has_rows_for_run_date",
            query=f"""
                SELECT CASE WHEN count(*) > 0 THEN 0 ELSE 1 END AS violations
                FROM {fact} WHERE pickup_date = DATE('{run_date}')
            """,
            expected=0,
            blocking=True,
            description=(
                "Freshness. An empty partition after a successful pipeline run "
                "means the landing zone was empty or a filter is wrong -- the "
                "failure mode that otherwise goes unnoticed for days."
            ),
        ),
        GateCheck(
            name="no_negative_revenue",
            query=f"""
                SELECT count(*) AS violations FROM {daily}
                WHERE total_revenue < 0 AND pickup_date = DATE('{run_date}')
            """,
            expected=0,
            blocking=True,
            description="A negative daily zone total cannot be correct after cleansing.",
        ),
        GateCheck(
            name="aggregate_reconciles_to_fact",
            query=f"""
                WITH f AS (
                    SELECT count(*) AS n FROM {fact}
                    WHERE pickup_date = DATE('{run_date}')
                ), a AS (
                    SELECT coalesce(sum(trip_count), 0) AS n FROM {daily}
                    WHERE pickup_date = DATE('{run_date}')
                )
                SELECT CASE WHEN f.n = a.n THEN 0 ELSE 1 END AS violations
                FROM f CROSS JOIN a
            """,
            expected=0,
            blocking=True,
            description=(
                "The aggregate must sum back to the fact row count. This is the "
                "single most valuable check in the suite: it catches a dropped "
                "GROUP BY key, a bad filter, or a stale aggregate refresh, none "
                "of which any row-level expectation can see."
            ),
        ),
        GateCheck(
            name="volume_within_historical_range",
            query=f"""
                WITH today AS (
                    SELECT count(*) AS n FROM {fact} WHERE pickup_date = DATE('{run_date}')
                ), baseline AS (
                    SELECT avg(daily_n) AS mean_n FROM (
                        SELECT pickup_date, count(*) AS daily_n FROM {fact}
                        WHERE pickup_date BETWEEN DATE('{run_date}') - INTERVAL 14 DAYS
                                              AND DATE('{run_date}') - INTERVAL 1 DAY
                        GROUP BY pickup_date
                    )
                )
                SELECT CASE
                         WHEN baseline.mean_n IS NULL THEN 0
                         WHEN today.n BETWEEN baseline.mean_n * 0.5 AND baseline.mean_n * 2.0 THEN 0
                         ELSE 1
                       END AS violations
                FROM today CROSS JOIN baseline
            """,
            expected=0,
            # Non-blocking: a genuine volume anomaly (a blizzard, a holiday)
            # should alert a human, not stop the warehouse from publishing.
            blocking=False,
            description=(
                "Volume anomaly detection against a 14-day mean. Catches "
                "partial loads, which pass every row-level rule because the "
                "rows that did arrive are individually perfect."
            ),
        ),
    ]


def run_quality_gate(spark: SparkSession, config: LakehouseConfig, run_date: str) -> list[dict]:
    """Execute every check; raise if any blocking check fails.

    All checks run before anything raises. Stopping at the first failure would
    hide the other four problems and turn one debugging session into five.
    """
    results: list[dict] = []
    failures: list[str] = []

    for check in build_checks(config, run_date):
        row = spark.sql(check.query).first()
        violations = int(row[0]) if row is not None and row[0] is not None else -1
        passed = violations == check.expected

        results.append(
            {
                "check": check.name,
                "violations": violations,
                "passed": passed,
                "blocking": check.blocking,
            }
        )

        status = "PASS" if passed else ("FAIL" if check.blocking else "WARN")
        print(f"[{status}] {check.name}: violations={violations}")
        if not passed:
            print(f"        why it matters: {check.description}")
            if check.blocking:
                failures.append(f"{check.name} (violations={violations})")

    if failures:
        raise QualityGateError(
            "Blocking data-quality checks failed for "
            f"{run_date}: {', '.join(failures)}. Gold tables were written but "
            "should be treated as unpublishable until resolved."
        )

    return results
