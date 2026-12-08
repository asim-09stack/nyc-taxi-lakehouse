# Databricks notebook source
# =============================================================================
# DLT -- Silver layer (trips)
#
# Where raw becomes trustworthy: typed, deduplicated, validated, enriched.
#
# Every @dlt.expect below is also a metric. DLT writes pass/fail counts per
# expectation per update into the pipeline event log, so data quality becomes a
# time series you can alert on, rather than a one-off assertion.
#
# All the actual logic is imported from nyc_taxi.transforms -- this file only
# wires functions to tables. That is what allows the same transformations to be
# unit tested without a pipeline.
# =============================================================================
import dlt
from pyspark.sql import functions as F

from nyc_taxi.config import load_config
from nyc_taxi.quality.expectations import (
    Severity,
    as_dlt_dict,
    silver_trip_expectations,
)
from nyc_taxi.transforms.cleansing import (
    add_trip_key,
    cast_raw_trips,
    derive_trip_metrics,
    flag_violations,
)
from nyc_taxi.transforms.enrichment import (
    add_time_attributes,
    classify_trip,
    decode_reference_codes,
    join_zone_dimension,
)

config = load_config(spark)  # noqa: F821

EXPECTATIONS = silver_trip_expectations(
    max_trip_distance_miles=config.max_trip_distance_miles,
    max_fare_amount=config.max_fare_amount,
    max_trip_duration_minutes=config.max_trip_duration_minutes,
)

# Split by severity so each group maps to the matching DLT decorator.
QUARANTINE_RULES = as_dlt_dict(
    [e for e in EXPECTATIONS if e.severity is Severity.QUARANTINE]
)
WARN_RULES = as_dlt_dict([e for e in EXPECTATIONS if e.severity is Severity.WARN])
BLOCKING_RULES = as_dlt_dict([e for e in EXPECTATIONS if e.severity is Severity.BLOCKING])


@dlt.view(name="trips_typed")
def trips_typed():
    """Type and derive, still carrying every row.

    A view rather than a table: this is an intermediate step with no
    independent consumer, so materialising it would double the storage and the
    write cost for no query benefit. DLT fuses views into the downstream table's
    plan.
    """
    raw = dlt.read_stream("trips_raw")
    typed = cast_raw_trips(raw)
    keyed = add_trip_key(typed)
    return derive_trip_metrics(keyed)


@dlt.table(
    name="trips_clean",
    comment=(
        "Deduplicated, validated trips. The contract every downstream consumer "
        "codes against."
    ),
    table_properties={
        "quality": "silver",
        "delta.enableChangeDataFeed": "true",
        "delta.autoOptimize.optimizeWrite": "true",
        # Liquid clustering instead of partitioning: pickup_date partitions
        # would create ~365 directories a year, and the high-cardinality
        # location columns cannot be partition keys at all. Clustering handles
        # both and adapts as query patterns shift, with no repartition job.
        "delta.feature.liquidClustering": "supported",
        "clusterByAuto": "true",
    },
)
# expect_all_or_drop: a row failing any quarantine rule is removed from this
# table. It is not lost -- trips_quarantine below recovers it from the same
# view, which is why the quarantine table reads from trips_typed rather than
# from here.
@dlt.expect_all_or_drop(QUARANTINE_RULES)
# expect_all: WARN rules record a metric and keep the row.
@dlt.expect_all(WARN_RULES)
# expect_all_or_fail: a NULL surrogate key means the upsert key is broken, so
# the update is aborted rather than publishing a corrupt table.
@dlt.expect_all_or_fail(BLOCKING_RULES)
def trips_clean():
    """Deduplicate, then enrich against the SCD2 zone dimension."""
    trips = dlt.read_stream("trips_typed")

    # Bounded state: without the watermark, the dedup state store grows for the
    # lifetime of the stream and the pipeline eventually dies on memory.
    deduped = trips.withWatermark(
        "pickup_ts", config.late_arrival_watermark
    ).dropDuplicatesWithinWatermark(["trip_key"])

    enriched = add_time_attributes(deduped)
    enriched = decode_reference_codes(enriched)
    enriched = classify_trip(enriched)

    # dlt.read (batch) not read_stream: the dimension is a small, slowly
    # changing table, and a stream-stream join here would need a watermark on
    # the dimension side and would hold state for both.
    #
    # dim_zone_resolved rather than dim_zone: APPLY CHANGES emits __START_AT /
    # __END_AT, and the view maps those onto the valid_from / valid_to contract
    # the transform library is written against.
    return join_zone_dimension(enriched, dlt.read("dim_zone_resolved"))


@dlt.table(
    name="trips_quarantine",
    comment=(
        "Rows rejected by silver, with the list of rules each one failed and "
        "the source file it came from."
    ),
    table_properties={"quality": "silver", "delta.autoOptimize.optimizeWrite": "true"},
    partition_cols=["_quarantine_date"],
)
def trips_quarantine():
    """Capture rejected rows for triage instead of discarding them.

    This table is the reason the ``_or_drop`` above is safe. Dropped rows land
    here with their violation list and ``_source_file``, so a bad upstream file
    is diagnosable in one GROUP BY. A pipeline that drops rows without a
    quarantine table is one that cannot answer "why is revenue down 2%?".
    """
    quarantine_rule_names = list(QUARANTINE_RULES) + list(BLOCKING_RULES)

    flagged = flag_violations(dlt.read_stream("trips_typed"), EXPECTATIONS)

    is_rejected = F.coalesce(
        F.arrays_overlap(
            F.col("dq_violations"),
            F.array(*[F.lit(r) for r in quarantine_rule_names]),
        ),
        F.lit(False),
    )

    return (
        flagged.where(is_rejected)
        .withColumn("_quarantined_at", F.current_timestamp())
        .withColumn("_quarantine_date", F.current_date())
    )
