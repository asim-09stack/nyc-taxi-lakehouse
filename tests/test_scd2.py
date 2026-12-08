"""Tests for the hand-written SCD Type 2 Delta MERGE.

These require real Delta tables, so they build their own Delta-enabled
SparkSession and are skipped when delta-spark is unavailable. The two-pass
MERGE is the subtlest code in the project; without these tests a regression
would silently stop recording history, and nobody would notice until someone
asked for a figure "as of last quarter".
"""

from __future__ import annotations

import pytest

delta = pytest.importorskip("delta", reason="delta-spark is required for SCD2 tests")

from nyc_taxi.ingest.scd2 import (  # noqa: E402
    current_dimension,
    initialise_dimension,
    merge_scd2,
    prepare_zone_source,
)

pytestmark = pytest.mark.spark

TRACKED = ["borough", "zone_name", "service_zone"]


@pytest.fixture(scope="module")
def delta_spark(tmp_path_factory):
    """A Delta-enabled local session with an isolated warehouse directory."""
    from delta import configure_spark_with_delta_pip
    from pyspark.sql import SparkSession

    warehouse = tmp_path_factory.mktemp("delta_warehouse")

    builder = (
        SparkSession.builder.appName("scd2_tests")
        .master("local[2]")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        .config("spark.sql.warehouse.dir", str(warehouse))
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
    )
    session = configure_spark_with_delta_pip(builder).getOrCreate()
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture
def zone_table(delta_spark, zone_source_rows):
    """A freshly initialised dimension table, unique per test."""
    import uuid

    table = f"dim_zone_{uuid.uuid4().hex[:8]}"
    source = prepare_zone_source(zone_source_rows(delta_spark))
    initialise_dimension(delta_spark, source, table, TRACKED)
    yield table
    delta_spark.sql(f"DROP TABLE IF EXISTS {table}")


@pytest.fixture
def zone_source_rows():
    """Factory so each test can build source data on the Delta session."""

    def _build(session, rows=None):
        rows = rows or [
            ("142", "Manhattan", "Lincoln Square East", "Yellow Zone"),
            ("236", "Manhattan", "Upper East Side North", "Yellow Zone"),
            ("132", "Queens", "JFK Airport", "Airports"),
        ]
        return session.createDataFrame(rows, ["LocationID", "Borough", "Zone", "service_zone"])

    return _build


class TestPrepareZoneSource:
    def test_drops_unparseable_ids(self, delta_spark, zone_source_rows):
        rows = [
            ("142", "Manhattan", "Lincoln Square East", "Yellow Zone"),
            ("not_a_number", "Unknown", "Unknown", "N/A"),
        ]
        out = prepare_zone_source(zone_source_rows(delta_spark, rows))
        assert out.count() == 1

    def test_deduplicates_repeated_keys(self, delta_spark, zone_source_rows):
        """A duplicated key would fan out every join against the dimension."""
        rows = [
            ("132", "Queens", "JFK Airport", "Airports"),
            ("132", "Queens", "JFK Airport", "Airports"),
        ]
        out = prepare_zone_source(zone_source_rows(delta_spark, rows))
        assert out.count() == 1


class TestInitialisation:
    def test_first_load_marks_everything_current(self, delta_spark, zone_table):
        table = delta_spark.table(zone_table)
        assert table.count() == 3
        assert table.where("is_current").count() == 3
        assert table.where("scd_version = 1").count() == 3


class TestMergeScd2:
    def test_unchanged_source_is_a_no_op(self, delta_spark, zone_table, zone_source_rows):
        """Idempotency: re-running must not create spurious versions.

        This is what makes a retried Workflow task safe. Without the attribute
        hash, every run would close and reopen every row.
        """
        source = prepare_zone_source(zone_source_rows(delta_spark))
        merge_scd2(delta_spark, source, zone_table, tracked_columns=TRACKED)

        table = delta_spark.table(zone_table)
        assert table.count() == 3, "no new versions should be created"
        assert table.where("is_current").count() == 3

    def test_changed_attribute_creates_a_new_version(
        self, delta_spark, zone_table, zone_source_rows
    ):
        """A rename must close the old row and open a new one."""
        rows = [
            ("142", "Manhattan", "Lincoln Square East RENAMED", "Yellow Zone"),
            ("236", "Manhattan", "Upper East Side North", "Yellow Zone"),
            ("132", "Queens", "JFK Airport", "Airports"),
        ]
        source = prepare_zone_source(zone_source_rows(delta_spark, rows))
        merge_scd2(delta_spark, source, zone_table, tracked_columns=TRACKED)

        history = delta_spark.table(zone_table).where("location_id = 142")
        assert history.count() == 2, "old and new versions must both exist"
        assert history.where("is_current").count() == 1
        assert history.where("is_current").first()["zone_name"] == ("Lincoln Square East RENAMED")

    def test_expired_version_retains_the_old_value(self, delta_spark, zone_table, zone_source_rows):
        """History must be preserved, not overwritten.

        If the expired row showed the new name, this would be SCD1 wearing an
        SCD2 schema -- and every historical report would restate itself.
        """
        rows = [("142", "Manhattan", "NEW NAME", "Yellow Zone")]
        source = prepare_zone_source(zone_source_rows(delta_spark, rows))
        merge_scd2(delta_spark, source, zone_table, tracked_columns=TRACKED)

        expired = (
            delta_spark.table(zone_table).where("location_id = 142 AND NOT is_current").first()
        )
        assert expired["zone_name"] == "Lincoln Square East"
        assert expired["valid_to"] is not None

    def test_new_key_is_inserted(self, delta_spark, zone_table, zone_source_rows):
        rows = [("999", "Staten Island", "Brand New Zone", "Boro Zone")]
        source = prepare_zone_source(zone_source_rows(delta_spark, rows))
        merge_scd2(delta_spark, source, zone_table, tracked_columns=TRACKED)

        added = delta_spark.table(zone_table).where("location_id = 999")
        assert added.count() == 1
        assert added.first()["scd_version"] == 1

    def test_validity_windows_do_not_overlap(self, delta_spark, zone_table, zone_source_rows):
        """Exactly one version must be valid at any instant.

        Overlapping windows would make the point-in-time join match twice and
        duplicate every trip in that zone.
        """
        for name in ("Name A", "Name B", "Name C"):
            source = prepare_zone_source(
                zone_source_rows(delta_spark, [("142", "Manhattan", name, "Yellow Zone")])
            )
            merge_scd2(delta_spark, source, zone_table, tracked_columns=TRACKED)

        overlaps = delta_spark.sql(
            f"""
            SELECT count(*) AS n
            FROM {zone_table} a
            JOIN {zone_table} b
              ON  a.location_id = b.location_id
              AND a.valid_from <> b.valid_from
              AND a.valid_from < b.valid_to
              AND b.valid_from < a.valid_to
            WHERE a.location_id = 142
            """
        ).first()["n"]
        assert overlaps == 0

    def test_only_one_current_row_per_key(self, delta_spark, zone_table, zone_source_rows):
        for name in ("Name A", "Name B"):
            source = prepare_zone_source(
                zone_source_rows(delta_spark, [("142", "Manhattan", name, "Yellow Zone")])
            )
            merge_scd2(delta_spark, source, zone_table, tracked_columns=TRACKED)

        duplicates = delta_spark.sql(
            f"""
            SELECT location_id FROM {zone_table}
            WHERE is_current GROUP BY location_id HAVING count(*) > 1
            """
        ).count()
        assert duplicates == 0

    def test_version_number_increments(self, delta_spark, zone_table, zone_source_rows):
        source = prepare_zone_source(
            zone_source_rows(delta_spark, [("142", "Manhattan", "V2", "Yellow Zone")])
        )
        merge_scd2(delta_spark, source, zone_table, tracked_columns=TRACKED)

        current = delta_spark.table(zone_table).where("location_id = 142 AND is_current").first()
        assert current["scd_version"] == 2


class TestCurrentDimension:
    def test_returns_only_current_rows(self, delta_spark, zone_table, zone_source_rows):
        source = prepare_zone_source(
            zone_source_rows(delta_spark, [("142", "Manhattan", "Changed", "Yellow Zone")])
        )
        merge_scd2(delta_spark, source, zone_table, tracked_columns=TRACKED)

        current = current_dimension(delta_spark, zone_table)
        assert current.count() == 3
        assert current.where("NOT is_current").count() == 0
