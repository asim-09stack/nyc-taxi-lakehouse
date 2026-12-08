#!/usr/bin/env python3
"""Generate synthetic NYC TLC yellow-taxi data for local or demo use.

Stdlib only -- no pandas, no pyarrow, no Spark -- so it runs anywhere and can
seed a workspace volume before any cluster exists.

The output is deliberately *not* clean. Real TLC files contain reversed
timestamps, zero-distance trips with positive fares, unparseable numerics and
out-of-range zone IDs, and a pipeline that has only ever seen perfect data is a
pipeline that has not been tested. The ``--dirty-rate`` flag controls the
proportion, defaulting to roughly what the real feed carries.

Usage:
    python scripts/generate_sample_data.py --rows 50000 --out local_data/
    python scripts/generate_sample_data.py --rows 1000 --dirty-rate 0 --out /tmp/clean
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import pathlib
import random

RAW_COLUMNS = [
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "RatecodeID",
    "store_and_fwd_flag",
    "PULocationID",
    "DOLocationID",
    "payment_type",
    "fare_amount",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "total_amount",
    "congestion_surcharge",
    "airport_fee",
]

# A realistic subset of the 265 TLC zones, weighted so Midtown and the airports
# dominate the way they do in the real feed. Uniform zone sampling would make
# the zone-pair features useless and hide join skew that production will hit.
ZONE_WEIGHTS: list[tuple[int, float]] = [
    (161, 0.10),  # Midtown Center
    (237, 0.08),  # Upper East Side South
    (236, 0.07),  # Upper East Side North
    (142, 0.06),  # Lincoln Square East
    (132, 0.06),  # JFK Airport
    (138, 0.05),  # LaGuardia Airport
    (170, 0.05),  # Murray Hill
    (230, 0.04),  # Times Sq / Theatre District
    (186, 0.04),  # Penn Station
    (48, 0.04),  # Clinton East
    (68, 0.03),  # East Chelsea
    (90, 0.03),  # Flatiron
    (249, 0.03),  # West Village
    (79, 0.03),  # East Village
    (7, 0.02),  # Astoria
    (255, 0.02),  # Williamsburg
    (33, 0.02),  # Brooklyn Heights
    (1, 0.01),  # Newark Airport
]

AIRPORT_ZONES = {132, 138, 1}

# Zones where the congestion surcharge applies (Manhattan below 60th St).
CONGESTION_ZONES = {161, 237, 236, 142, 170, 230, 186, 48, 68, 90, 249, 79}


def _weighted_zone(rng: random.Random) -> int:
    """Sample a zone from the weighted distribution."""
    roll = rng.random()
    cumulative = 0.0
    for zone, weight in ZONE_WEIGHTS:
        cumulative += weight
        if roll <= cumulative:
            return zone
    return ZONE_WEIGHTS[0][0]


def _demand_weighted_hour(rng: random.Random) -> int:
    """Sample an hour following the real NYC taxi demand curve.

    A uniform hour would flatten the rush-hour peaks, which are the whole point
    of the hourly demand mart and a major feature for the duration model.
    """
    # Relative demand by hour, 00:00 .. 23:00.
    curve = [
        3,
        2,
        1.5,
        1,
        0.8,
        1,
        2.5,
        5,
        7,
        6,  # 00-09
        5,
        5.5,
        6,
        6,
        6.5,
        7,
        8,
        9.5,
        9,
        8,  # 10-19
        7,
        6.5,
        5.5,
        4,  # 20-23
    ]
    total = sum(curve)
    roll = rng.random() * total
    cumulative = 0.0
    for hour, weight in enumerate(curve):
        cumulative += weight
        if roll <= cumulative:
            return hour
    return 12


def _clean_trip(rng: random.Random, start: dt.date, days: int) -> dict[str, str]:
    """Build one plausible, internally consistent trip."""
    pickup_zone = _weighted_zone(rng)
    dropoff_zone = _weighted_zone(rng)
    is_airport = pickup_zone in AIRPORT_ZONES or dropoff_zone in AIRPORT_ZONES

    day = start + dt.timedelta(days=rng.randrange(days))
    hour = _demand_weighted_hour(rng)
    pickup = dt.datetime.combine(day, dt.time(hour, rng.randrange(60), rng.randrange(60)))

    # Airport runs are long; intra-Manhattan hops are short.
    if is_airport:
        distance = round(rng.uniform(8.0, 22.0), 2)
    elif pickup_zone == dropoff_zone:
        distance = round(rng.uniform(0.4, 2.0), 2)
    else:
        distance = round(rng.uniform(0.8, 7.5), 2)

    # Rush hour means lower speed for the same distance.
    rush = hour in (7, 8, 9, 16, 17, 18, 19)
    speed = rng.uniform(6.0, 11.0) if rush else rng.uniform(10.0, 22.0)
    duration_minutes = max(1.0, (distance / speed) * 60 * rng.uniform(0.85, 1.25))
    dropoff = pickup + dt.timedelta(minutes=duration_minutes)

    # NYC fare formula: $3.00 base + $0.70 per 1/5 mile, roughly.
    fare = round(3.00 + distance * 3.50 + (duration_minutes * 0.35), 2)
    if is_airport and pickup_zone == 132:
        fare = round(rng.uniform(70.0, 75.0), 2)  # flat JFK rate

    payment_type = 1 if rng.random() < 0.72 else 2  # mostly card
    # Cash tips never reach the meter -- this is why tip analysis must filter
    # to card trips, and the generator reproduces that artefact faithfully.
    tip = round(fare * rng.uniform(0.10, 0.30), 2) if payment_type == 1 else 0.0

    extra = 1.00 if rush else 0.0
    mta_tax = 0.50
    improvement = 0.30
    tolls = round(rng.uniform(6.0, 7.0), 2) if is_airport and rng.random() < 0.4 else 0.0
    congestion = 2.50 if pickup_zone in CONGESTION_ZONES else 0.0
    airport_fee = 1.75 if pickup_zone in (132, 138) else 0.0

    total = round(fare + extra + mta_tax + tip + tolls + improvement + congestion + airport_fee, 2)

    return {
        "VendorID": str(rng.choice([1, 2, 2, 2])),
        "tpep_pickup_datetime": pickup.strftime("%Y-%m-%d %H:%M:%S"),
        "tpep_dropoff_datetime": dropoff.strftime("%Y-%m-%d %H:%M:%S"),
        "passenger_count": str(rng.choice([1, 1, 1, 2, 2, 3, 4])),
        "trip_distance": f"{distance:.2f}",
        "RatecodeID": "2" if pickup_zone == 132 else "1",
        "store_and_fwd_flag": "N" if rng.random() < 0.98 else "Y",
        "PULocationID": str(pickup_zone),
        "DOLocationID": str(dropoff_zone),
        "payment_type": str(payment_type),
        "fare_amount": f"{fare:.2f}",
        "extra": f"{extra:.2f}",
        "mta_tax": f"{mta_tax:.2f}",
        "tip_amount": f"{tip:.2f}",
        "tolls_amount": f"{tolls:.2f}",
        "improvement_surcharge": f"{improvement:.2f}",
        "total_amount": f"{total:.2f}",
        "congestion_surcharge": f"{congestion:.2f}",
        "airport_fee": f"{airport_fee:.2f}",
    }


def _corrupt(row: dict[str, str], rng: random.Random) -> dict[str, str]:
    """Apply one realistic defect, matching a quarantine rule in the pipeline.

    Each corruption maps to a specific expectation, so the quarantine table
    should show a spread across rules rather than one dominant failure.
    """
    row = dict(row)
    defect = rng.choice(
        [
            "reversed_timestamps",
            "zero_distance",
            "unparseable_numeric",
            "bad_zone_id",
            "negative_fare",
            "absurd_passengers",
            "missing_timestamp",
        ]
    )

    if defect == "reversed_timestamps":
        row["tpep_pickup_datetime"], row["tpep_dropoff_datetime"] = (
            row["tpep_dropoff_datetime"],
            row["tpep_pickup_datetime"],
        )
    elif defect == "zero_distance":
        row["trip_distance"] = "0.00"
    elif defect == "unparseable_numeric":
        row["trip_distance"] = rng.choice(["N/A", "", "null", "-"])
    elif defect == "bad_zone_id":
        row["PULocationID"] = rng.choice(["0", "999", "-1"])
    elif defect == "negative_fare":
        row["fare_amount"] = f"-{row['fare_amount']}"
    elif defect == "absurd_passengers":
        row["passenger_count"] = rng.choice(["0", "77", "99"])
    elif defect == "missing_timestamp":
        row["tpep_pickup_datetime"] = ""

    return row


ZONE_LOOKUP_ROWS = [
    (1, "EWR", "Newark Airport", "EWR"),
    (7, "Queens", "Astoria", "Boro Zone"),
    (33, "Brooklyn", "Brooklyn Heights", "Boro Zone"),
    (48, "Manhattan", "Clinton East", "Yellow Zone"),
    (68, "Manhattan", "East Chelsea", "Yellow Zone"),
    (79, "Manhattan", "East Village", "Yellow Zone"),
    (90, "Manhattan", "Flatiron", "Yellow Zone"),
    (132, "Queens", "JFK Airport", "Airports"),
    (138, "Queens", "LaGuardia Airport", "Airports"),
    (142, "Manhattan", "Lincoln Square East", "Yellow Zone"),
    (161, "Manhattan", "Midtown Center", "Yellow Zone"),
    (170, "Manhattan", "Murray Hill", "Yellow Zone"),
    (186, "Manhattan", "Penn Station/Madison Sq West", "Yellow Zone"),
    (230, "Manhattan", "Times Sq/Theatre District", "Yellow Zone"),
    (236, "Manhattan", "Upper East Side North", "Yellow Zone"),
    (237, "Manhattan", "Upper East Side South", "Yellow Zone"),
    (249, "Manhattan", "West Village", "Yellow Zone"),
    (255, "Brooklyn", "Williamsburg (North Side)", "Boro Zone"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10_000)
    parser.add_argument("--out", default="local_data", help="Output directory")
    parser.add_argument("--start-date", default="2026-03-01")
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument(
        "--dirty-rate",
        type=float,
        default=0.03,
        help="Fraction of rows given a realistic defect (0 disables).",
    )
    parser.add_argument("--seed", type=int, default=42, help="For reproducible output.")
    args = parser.parse_args()

    if not 0.0 <= args.dirty_rate <= 1.0:
        parser.error("--dirty-rate must be between 0 and 1")

    rng = random.Random(args.seed)
    start = dt.date.fromisoformat(args.start_date)

    out_dir = pathlib.Path(args.out)
    (out_dir / "reference").mkdir(parents=True, exist_ok=True)

    trips_path = out_dir / f"yellow_tripdata_{args.start_date}.csv"
    dirty_count = 0

    with trips_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_COLUMNS)
        writer.writeheader()
        for _ in range(args.rows):
            row = _clean_trip(rng, start, args.days)
            if rng.random() < args.dirty_rate:
                row = _corrupt(row, rng)
                dirty_count += 1
            writer.writerow(row)

    lookup_path = out_dir / "reference" / "taxi_zone_lookup.csv"
    with lookup_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["LocationID", "Borough", "Zone", "service_zone"])
        writer.writerows(ZONE_LOOKUP_ROWS)

    print(f"Wrote {args.rows:,} trips to {trips_path}")
    print(f"  defective rows: {dirty_count:,} ({dirty_count / args.rows:.2%})")
    print(f"Wrote {len(ZONE_LOOKUP_ROWS)} zones to {lookup_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
