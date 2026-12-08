"""Bronze -> silver: typing, derivation, deduplication, quarantine."""

from __future__ import annotations

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

from nyc_taxi.quality.expectations import Expectation, Severity

# Raw TLC column -> (silver column, target type).
# The TLC's naming is inconsistent (mixed case, vendor-specific prefixes), so
# the rename happens once, here, and nothing downstream sees a backtick.
_COLUMN_MAP: list[tuple[str, str, str]] = [
    ("VendorID", "vendor_id", "int"),
    ("tpep_pickup_datetime", "pickup_ts", "timestamp"),
    ("tpep_dropoff_datetime", "dropoff_ts", "timestamp"),
    ("passenger_count", "passenger_count", "int"),
    ("trip_distance", "trip_distance_miles", "double"),
    ("RatecodeID", "rate_code_id", "int"),
    ("PULocationID", "pickup_location_id", "int"),
    ("DOLocationID", "dropoff_location_id", "int"),
    ("payment_type", "payment_type_id", "int"),
    ("fare_amount", "fare_amount", "double"),
    ("extra", "extra_amount", "double"),
    ("mta_tax", "mta_tax", "double"),
    ("tip_amount", "tip_amount", "double"),
    ("tolls_amount", "tolls_amount", "double"),
    ("improvement_surcharge", "improvement_surcharge", "double"),
    ("congestion_surcharge", "congestion_surcharge", "double"),
    ("airport_fee", "airport_fee", "double"),
    ("total_amount", "total_amount", "double"),
]

# Business key: the natural identity of a trip in a feed that has no trip ID.
# Vendor + both timestamps + both zones + total is unique in practice and, more
# importantly, is stable across redeliveries of the same file.
_BUSINESS_KEY = [
    "vendor_id",
    "pickup_ts",
    "dropoff_ts",
    "pickup_location_id",
    "dropoff_location_id",
    "total_amount",
]


def _source_or_null(df: DataFrame, name: str, sql_type: str) -> Column:
    """Reference a raw column, substituting a typed NULL when it is absent.

    TLC files predating 2019 have no ``congestion_surcharge``, and pre-2022
    files have no ``airport_fee``. Backfilling across that boundary would fail
    on a missing-column error, so absent inputs become explicit NULLs and the
    reconciliation expectation treats them as zero.
    """
    if name in df.columns:
        return F.expr(f"try_cast(`{name}` AS {sql_type})")
    return F.lit(None).cast(sql_type)


def cast_raw_trips(df: DataFrame) -> DataFrame:
    """Type the raw feed, using ``try_cast`` so bad values become NULL.

    A plain ``cast`` would be fine, but ``try_cast`` is the deliberate choice:
    with ANSI mode enabled (the default on recent runtimes) a plain cast of
    ``"N/A"`` to double raises and kills the whole micro-batch. ``try_cast``
    yields NULL, the row fails an expectation, and it lands in quarantine with
    the other 400 rows from that file instead of taking the pipeline down.
    """
    projections = [
        _source_or_null(df, raw, sql_type).alias(target) for raw, target, sql_type in _COLUMN_MAP
    ]

    # 'Y'/'N' store-and-forward flag -> real boolean.
    projections.append(
        F.when(F.upper(F.trim(F.col("store_and_fwd_flag"))) == "Y", F.lit(True))
        .when(F.upper(F.trim(F.col("store_and_fwd_flag"))) == "N", F.lit(False))
        .otherwise(F.lit(None))
        .cast("boolean")
        .alias("store_and_fwd")
        if "store_and_fwd_flag" in df.columns
        else F.lit(None).cast("boolean").alias("store_and_fwd")
    )

    # Carry ingest provenance through untouched.
    passthrough = [F.col(c) for c in df.columns if c.startswith("_") and c != "_rescued_data"]
    if "_rescued_data" in df.columns:
        passthrough.append(F.col("_rescued_data"))

    return df.select(*projections, *passthrough)


def derive_trip_metrics(df: DataFrame) -> DataFrame:
    """Add the derived measures every downstream consumer would otherwise redo.

    Computing duration, speed and tip percentage once in silver -- rather than
    in each dashboard query -- is what stops three teams from publishing three
    different "average trip time" numbers.
    """
    duration_minutes = F.expr(
        "try_divide(unix_timestamp(dropoff_ts) - unix_timestamp(pickup_ts), 60.0)"
    )

    out = df.withColumn("trip_duration_minutes", F.round(duration_minutes, 3))

    # try_divide returns NULL on a zero denominator instead of raising or
    # producing Infinity, which keeps zero-duration meter errors from becoming
    # infinite speeds in the percentile stats.
    out = out.withColumn(
        "avg_speed_mph",
        F.round(
            F.expr("try_divide(trip_distance_miles, try_divide(trip_duration_minutes, 60.0))"),
            2,
        ),
    )

    # Tip percentage is defined against fare, not total: tipping on tolls and
    # surcharges is not a behaviour anyone wants to model.
    out = out.withColumn(
        "tip_percentage",
        F.round(F.expr("try_divide(tip_amount, fare_amount) * 100"), 2),
    )

    return out.withColumn("pickup_date", F.to_date("pickup_ts"))


def add_trip_key(df: DataFrame) -> DataFrame:
    """Attach a deterministic surrogate key.

    SHA-256 over the business key rather than ``monotonically_increasing_id``
    or a UUID: the key has to be reproducible so that reprocessing the same
    source file MERGEs onto the existing rows instead of duplicating them.

    NULL components are coalesced to a sentinel before hashing, because
    ``concat_ws`` skips NULLs -- which would make ``(1, NULL, 'b')`` and
    ``(1, 'b', NULL)`` collide on the same key.
    """
    parts = [F.coalesce(F.col(c).cast("string"), F.lit("~")) for c in _BUSINESS_KEY]
    return df.withColumn("trip_key", F.sha2(F.concat_ws("|", *parts), 256))


def deduplicate_trips(df: DataFrame, watermark: str | None = None) -> DataFrame:
    """Collapse redeliveries of the same trip, keeping the newest ingest.

    Two code paths because streaming and batch have genuinely different
    semantics:

    * Streaming -- ``dropDuplicatesWithinWatermark`` bounds the state store.
      Without a watermark the state grows forever and the stream eventually
      dies on OOM.
    * Batch -- a window ranked by ingest time, so a corrected redelivery wins
      over the original. ``dropDuplicates`` alone would keep an arbitrary row,
      which makes the result non-deterministic across runs.
    """
    if df.isStreaming:
        if watermark is None:
            raise ValueError("Streaming deduplication requires a watermark to bound state growth.")
        return df.withWatermark("pickup_ts", watermark).dropDuplicatesWithinWatermark(["trip_key"])

    order_col = "_ingested_at" if "_ingested_at" in df.columns else "pickup_ts"
    ranked = Window.partitionBy("trip_key").orderBy(F.col(order_col).desc_nulls_last())
    return (
        df.withColumn("_dedupe_rank", F.row_number().over(ranked))
        .where(F.col("_dedupe_rank") == 1)
        .drop("_dedupe_rank")
    )


def flag_violations(df: DataFrame, expectations: list[Expectation]) -> DataFrame:
    """Add a ``dq_violations`` array naming every rule the row failed.

    An array rather than a boolean, so quarantine triage answers "what is wrong
    with this file?" directly from a GROUP BY instead of re-running the rules.
    """
    failed = [
        F.when(F.expr(e.negated()), F.lit(e.name)).otherwise(F.lit(None)) for e in expectations
    ]
    violations = F.array_compact(F.array(*failed)) if failed else F.array()
    return df.withColumn("dq_violations", violations)


def split_quarantine(df: DataFrame, expectations: list[Expectation]) -> tuple[DataFrame, DataFrame]:
    """Partition rows into (publishable, quarantined).

    WARN-severity failures stay in the clean set and are only annotated. A row
    with an implausible passenger count but correct financials is still a valid
    revenue record, and dropping it would understate revenue -- a worse
    outcome than carrying a soft flag.

    Returns ``(clean, quarantined)``; both keep ``dq_violations`` so the clean
    set remains auditable rather than laundering its own warnings.
    """
    quarantine_rules = [
        e.name for e in expectations if e.severity in (Severity.QUARANTINE, Severity.BLOCKING)
    ]

    flagged = flag_violations(df, expectations)
    hard_failure = F.arrays_overlap(
        F.col("dq_violations"), F.array(*[F.lit(r) for r in quarantine_rules])
    )
    # arrays_overlap yields NULL when either array is empty, so a clean row
    # must be detected as "not TRUE" rather than "FALSE".
    is_quarantined = F.coalesce(hard_failure, F.lit(False))

    clean = flagged.where(~is_quarantined)
    quarantined = flagged.where(is_quarantined).withColumn("_quarantined_at", F.current_timestamp())
    return clean, quarantined
