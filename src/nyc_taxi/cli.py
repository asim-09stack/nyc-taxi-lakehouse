"""Console entry points exposed by the built wheel.

Workflow tasks invoke these via ``python_wheel_task`` instead of pointing at a
notebook. The reasons are practical: a wheel entry point is importable (so it
can be unit tested), its arguments are validated by argparse (so a typo in a
job parameter fails immediately with a usage message rather than 20 minutes in),
and the code is version-pinned to a build artifact rather than to whatever is
currently sitting in a workspace file.
"""

from __future__ import annotations

import argparse
import sys

from nyc_taxi.config import load_config
from nyc_taxi.utils.spark import get_spark


def check_landing() -> int:
    """Fail fast when the landing zone has no new files to process.

    Spending 20 minutes of cluster time to discover there was nothing to ingest
    is both expensive and misleading -- the run goes green and nobody notices
    the upstream feed has stopped. This task makes an empty feed an explicit,
    visible outcome.
    """
    parser = argparse.ArgumentParser(description="Verify the Auto Loader landing zone.")
    parser.add_argument("--landing-path", required=True)
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Exit 0 on an empty landing zone (used for first-run bootstrap).",
    )
    args = parser.parse_args()

    spark = get_spark("check_landing")

    # dbutils is only injected into notebooks, so listing goes through the JVM
    # filesystem API, which works from a wheel entry point too.
    jvm = spark._jvm
    hadoop_conf = spark._jsc.hadoopConfiguration()
    path = jvm.org.apache.hadoop.fs.Path(args.landing_path)
    fs = path.getFileSystem(hadoop_conf)

    if not fs.exists(path):
        print(f"Landing path does not exist: {args.landing_path}")
        return 0 if args.allow_empty else 1

    files = [e for e in fs.listStatus(path) if e.isFile()]
    total_bytes = sum(e.getLen() for e in files)
    print(f"Landing zone: {len(files)} file(s), {total_bytes / 1_048_576:.2f} MiB")

    if not files and not args.allow_empty:
        print("No files to ingest -- check the upstream feed.")
        return 1
    return 0


def quality_gate() -> int:
    """Run the post-load quality gate against the gold layer."""
    parser = argparse.ArgumentParser(description="Post-load data-quality gate.")
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--gold-schema", default="gold")
    parser.add_argument("--silver-schema", default="silver")
    parser.add_argument("--run-date", required=True, help="ISO date, e.g. 2026-12-08")
    args = parser.parse_args()

    from nyc_taxi.quality.gate import QualityGateError, run_quality_gate

    spark = get_spark("quality_gate")
    config = load_config(
        spark,
        catalog=args.catalog,
        gold_schema=args.gold_schema,
        silver_schema=args.silver_schema,
    )

    try:
        run_quality_gate(spark, config, args.run_date)
    except QualityGateError as exc:
        # Printed rather than raised so the Workflow task log leads with the
        # readable summary instead of a stack trace.
        print(f"\nQUALITY GATE FAILED\n{exc}", file=sys.stderr)
        return 1

    print("\nQuality gate passed.")
    return 0


def build_features() -> int:
    """Materialise the ML feature table in Unity Catalog."""
    parser = argparse.ArgumentParser(description="Build the trip-duration feature table.")
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--gold-schema", default="gold")
    parser.add_argument("--lookback-days", type=int, default=90)
    args = parser.parse_args()

    from nyc_taxi.ml.features import build_training_set

    spark = get_spark("build_features")
    config = load_config(spark, catalog=args.catalog, gold_schema=args.gold_schema)

    fact = spark.table(config.gold("fact_trip")).where(
        f"pickup_date >= current_date() - INTERVAL {args.lookback_days} DAYS"
    )

    features = build_training_set(fact)
    target = config.gold("ml_trip_duration_features")

    (
        features.write.format("delta")
        .mode("overwrite")
        # Replacing only the lookback window would require dynamic partition
        # overwrite; a full replace is simpler and the table is small.
        .option("overwriteSchema", "true")
        .saveAsTable(target)
    )

    count = spark.table(target).count()
    print(f"Wrote {count:,} rows to {target}")
    return 0


def _main_check_landing() -> None:
    sys.exit(check_landing())


def _main_quality_gate() -> None:
    sys.exit(quality_gate())


def _main_build_features() -> None:
    sys.exit(build_features())
