# Databricks notebook source
# =============================================================================
# DLT -- Silver dimensions
#
# The zone dimension, maintained as SCD Type 2 by APPLY CHANGES INTO.
#
# This is the declarative counterpart to the hand-written MERGE in
# nyc_taxi/ingest/scd2.py. Both are in the project on purpose: APPLY CHANGES is
# what you should reach for inside a pipeline, and the manual MERGE is what you
# need when the dimension is maintained anywhere else.
# =============================================================================
import dlt
from pyspark.sql import functions as F

from nyc_taxi.config import load_config
from nyc_taxi.ingest.scd2 import prepare_zone_source
from nyc_taxi.schemas import PAYMENT_TYPE_LOOKUP, RATE_CODE_LOOKUP, VENDOR_LOOKUP

config = load_config(spark)  # noqa: F821


@dlt.view(name="zone_changes")
def zone_changes():
    """Normalise the raw zone feed into APPLY CHANGES input shape.

    A sequencing column is required so APPLY CHANGES can order versions. The
    TLC file carries no version or updated-at field, so ingest time stands in:
    the file that arrived later represents the newer truth.
    """
    raw = dlt.read("zones_raw")
    prepared = prepare_zone_source(raw)

    if "_ingested_at" in raw.columns:
        sequence = F.coalesce(
            raw.select(F.max("_ingested_at")).first()[0], F.current_timestamp()
        )
        return prepared.withColumn("_sequence_ts", F.lit(sequence).cast("timestamp"))

    return prepared.withColumn("_sequence_ts", F.current_timestamp())


# The streaming table that APPLY CHANGES writes into must be declared empty
# first; DLT then manages its history.
dlt.create_streaming_table(
    name="dim_zone",
    comment=(
        "SCD Type 2 zone dimension. Carries full history so a trip is always "
        "labelled with the zone name that was in effect when it happened."
    ),
    table_properties={
        "quality": "silver",
        "delta.enableChangeDataFeed": "true",
    },
)

dlt.apply_changes(
    target="dim_zone",
    source="zone_changes",
    keys=["location_id"],
    # Orders versions of the same key. Out-of-order arrivals are handled by
    # DLT rather than by hand-rolled rank windows.
    sequence_by=F.col("_sequence_ts"),
    # SCD 2 keeps history by adding __START_AT / __END_AT. SCD 1 would
    # overwrite in place and make historical reporting restate itself every
    # time a zone is renamed.
    stored_as_scd_type=2,
    # Housekeeping columns should not become dimension attributes.
    except_column_list=["_sequence_ts", "_ingested_at", "_rescued_data"],
    # Attributes that trigger a new version. Omitting this would open a new
    # version on any column change, including ones nobody tracks.
    track_history_column_list=["borough", "zone_name", "service_zone"],
)


@dlt.view(
    name="dim_zone_resolved",
    comment="dim_zone with APPLY CHANGES validity columns renamed to the project convention.",
)
def dim_zone_resolved():
    """Adapt APPLY CHANGES output to the join contract.

    ``apply_changes`` with ``stored_as_scd_type=2`` names its validity columns
    ``__START_AT`` and ``__END_AT``, and leaves ``__END_AT`` NULL on the current
    version. :func:`join_zone_dimension` expects ``valid_from`` / ``valid_to``
    with an open-ended high date, so the mapping happens once here rather than
    leaking DLT-specific column names into the shared transform library.
    """
    return dlt.read("dim_zone").select(
        "location_id",
        "borough",
        "zone_name",
        "service_zone",
        F.col("__START_AT").alias("valid_from"),
        F.coalesce(
            F.col("__END_AT"), F.lit("9999-12-31").cast("timestamp")
        ).alias("valid_to"),
        F.col("__END_AT").isNull().alias("is_current"),
    )


@dlt.table(
    name="dim_vendor",
    comment="Vendor code decode table.",
    table_properties={"quality": "silver"},
)
def dim_vendor():
    """Static decode dimension, generated from the lookup in code.

    Generated rather than loaded from a file: the mapping is published by the
    TLC in a PDF data dictionary, not as data. Keeping it in version control
    means a change to it is reviewed in a pull request.
    """
    rows = [(code, label) for code, label in sorted(VENDOR_LOOKUP.items())]
    return spark.createDataFrame(rows, "vendor_id INT, vendor_name STRING")  # noqa: F821


@dlt.table(
    name="dim_rate_code",
    comment="Rate code decode table.",
    table_properties={"quality": "silver"},
)
def dim_rate_code():
    rows = [(code, label) for code, label in sorted(RATE_CODE_LOOKUP.items())]
    return spark.createDataFrame(rows, "rate_code_id INT, rate_code_desc STRING")  # noqa: F821


@dlt.table(
    name="dim_payment_type",
    comment="Payment type decode table.",
    table_properties={"quality": "silver"},
)
def dim_payment_type():
    rows = [(code, label) for code, label in sorted(PAYMENT_TYPE_LOOKUP.items())]
    return spark.createDataFrame(  # noqa: F821
        rows, "payment_type_id INT, payment_type_desc STRING"
    )
