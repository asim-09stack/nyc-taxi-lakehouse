"""Data-quality expectations, defined once and consumed in three places.

The same rule objects drive:

1. ``@dlt.expect_all`` decorators in the declarative pipeline,
2. the quarantine split in :mod:`nyc_taxi.transforms.cleansing`,
3. the pytest suite.

Keeping one definition is the point. The common failure in a lakehouse project
is a rule that is enforced in the pipeline but absent from the tests, so nobody
notices when a refactor quietly drops it.

Each rule is expressed as a SQL boolean that must be TRUE for a row to pass,
because that is the form DLT expectations take and SQL survives the trip into
``@dlt.expect`` unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Severity(str, Enum):
    """What should happen when a row violates the rule.

    WARN     -- record the violation as a metric, keep the row.
    QUARANTINE -- route the row to a side table for investigation.
    BLOCKING -- the dataset is not publishable; fail the pipeline update.
    """

    WARN = "warn"
    QUARANTINE = "quarantine"
    BLOCKING = "blocking"


@dataclass(frozen=True)
class Expectation:
    """A named, documented data-quality rule."""

    name: str
    constraint: str
    severity: Severity
    rationale: str

    def negated(self) -> str:
        """SQL that is TRUE for rows that *fail* this rule.

        ``NOT (c)`` alone is not enough: in SQL three-valued logic a NULL inside
        the constraint makes ``NOT(c)`` evaluate to NULL, so a row with a NULL
        key would pass straight through the quarantine filter. Coalescing the
        constraint to FALSE first treats "unknown" as a violation, which is the
        conservative choice for a quarantine split.
        """
        return f"NOT (coalesce({self.constraint}, false))"


def silver_trip_expectations(
    max_trip_distance_miles: float = 150.0,
    max_fare_amount: float = 1000.0,
    max_trip_duration_minutes: float = 480.0,
    min_trip_duration_minutes: float = 1.0,
    max_passenger_count: int = 8,
) -> list[Expectation]:
    """Rules applied to a typed trip record before it reaches silver.

    Thresholds are parameters rather than constants so the DLT pipeline can
    tighten them from its ``configuration`` block without a code deploy.
    """
    return [
        Expectation(
            name="valid_trip_key",
            constraint="trip_key IS NOT NULL",
            severity=Severity.BLOCKING,
            rationale=(
                "The surrogate key drives the MERGE into silver. A NULL key "
                "would make the upsert non-deterministic, so this is fatal "
                "rather than quarantinable."
            ),
        ),
        Expectation(
            name="pickup_before_dropoff",
            constraint="dropoff_ts > pickup_ts",
            severity=Severity.QUARANTINE,
            rationale=(
                "Reversed or equal timestamps come from meter resets. They "
                "would produce negative durations and poison the ETA model."
            ),
        ),
        Expectation(
            name="timestamps_present",
            constraint="pickup_ts IS NOT NULL AND dropoff_ts IS NOT NULL",
            severity=Severity.QUARANTINE,
            rationale="A trip without a time cannot be placed on the date dimension.",
        ),
        Expectation(
            name="plausible_duration",
            constraint=(
                f"trip_duration_minutes BETWEEN {min_trip_duration_minutes} "
                f"AND {max_trip_duration_minutes}"
            ),
            severity=Severity.QUARANTINE,
            rationale=(
                "Sub-minute trips are cancelled hails; multi-day trips are "
                "meters left running overnight. Both skew duration percentiles."
            ),
        ),
        Expectation(
            name="plausible_distance",
            constraint=(
                "trip_distance_miles > 0 AND " f"trip_distance_miles <= {max_trip_distance_miles}"
            ),
            severity=Severity.QUARANTINE,
            rationale=(
                "Zero distance with a positive fare is a known GPS dropout; "
                "distances past ~150mi exceed any legal NYC medallion fare."
            ),
        ),
        Expectation(
            name="non_negative_fare",
            constraint="fare_amount >= 0",
            severity=Severity.QUARANTINE,
            rationale=(
                "Negative fares are refund adjustments posted against the "
                "original trip. They belong in a reversals table, not revenue."
            ),
        ),
        Expectation(
            name="plausible_fare_ceiling",
            constraint=f"fare_amount <= {max_fare_amount}",
            severity=Severity.WARN,
            rationale=(
                "Large fares are rare but real (long-distance negotiated "
                "rates), so these are flagged for review rather than dropped."
            ),
        ),
        Expectation(
            name="plausible_passenger_count",
            constraint=(
                f"passenger_count IS NULL OR passenger_count BETWEEN 0 "
                f"AND {max_passenger_count}"
            ),
            severity=Severity.WARN,
            rationale=(
                "Driver-entered field, frequently 0. Not worth quarantining a "
                "row with otherwise-valid financials over a soft attribute."
            ),
        ),
        Expectation(
            name="known_location_ids",
            constraint=(
                "pickup_location_id BETWEEN 1 AND 265 " "AND dropoff_location_id BETWEEN 1 AND 265"
            ),
            severity=Severity.QUARANTINE,
            rationale=(
                "The TLC zone lookup defines IDs 1-265. Anything else will "
                "not join to the zone dimension and would vanish in reporting."
            ),
        ),
        Expectation(
            name="total_reconciles_to_components",
            constraint=(
                "total_amount IS NULL OR abs(total_amount - ("
                "coalesce(fare_amount,0) + coalesce(extra_amount,0) + "
                "coalesce(mta_tax,0) + coalesce(tip_amount,0) + "
                "coalesce(tolls_amount,0) + coalesce(improvement_surcharge,0) + "
                "coalesce(congestion_surcharge,0) + coalesce(airport_fee,0))) <= 0.02"
            ),
            severity=Severity.WARN,
            rationale=(
                "Financial reconciliation: the published total should equal the "
                "sum of its parts within rounding. Drift here means the TLC "
                "added a surcharge column the pipeline has not mapped yet -- "
                "the single most useful upstream-change alarm in this project."
            ),
        ),
    ]


def blocking_expectations(expectations: list[Expectation]) -> list[Expectation]:
    """Subset whose violation should fail the pipeline update outright."""
    return [e for e in expectations if e.severity is Severity.BLOCKING]


def as_dlt_dict(expectations: list[Expectation]) -> dict[str, str]:
    """Shape the rules take when handed to ``dlt.expect_all*``."""
    return {e.name: e.constraint for e in expectations}
