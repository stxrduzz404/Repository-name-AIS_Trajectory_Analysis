from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


EARTH_RADIUS_KM = 6371.0088

REQUIRED_TRAJECTORY_COLUMNS = {
    "timestamp",
    "mmsi",
    "lat",
    "lon",
}

TRAJECTORY_FEATURE_COLUMNS = [
    "segment_distance_km",
    "time_gap_s",
    "implied_speed_kmh",
    "implied_speed_knots",
]


def add_trajectory_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add basic trajectory features to AIS data.

    The input DataFrame must use the project standard schema.

    Features added:
    - segment_distance_km
    - time_gap_s
    - implied_speed_kmh
    - implied_speed_knots

    The calculation is performed independently for each MMSI,
    so trajectories from different vessels are never connected.

    Parameters
    ----------
    df:
        AIS DataFrame using the project standard schema.

    Returns
    -------
    pd.DataFrame
        A copy of the input DataFrame with trajectory features added.
    """

    # --------------------------------------------------
    # 1. Check required columns
    # --------------------------------------------------

    missing_columns = (
        REQUIRED_TRAJECTORY_COLUMNS
        - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            "AIS data is missing trajectory columns: "
            f"{sorted(missing_columns)}"
        )

    # Do not modify the original DataFrame
    result = df.copy()

    # --------------------------------------------------
    # 2. Normalize core data types
    # --------------------------------------------------

    result["timestamp"] = pd.to_datetime(
        result["timestamp"],
        errors="coerce",
        utc=True,
    )

    result["mmsi"] = pd.to_numeric(
        result["mmsi"],
        errors="coerce",
    ).astype("Int64")

    for column in ["lat", "lon"]:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    # --------------------------------------------------
    # 3. Sort each vessel trajectory
    # --------------------------------------------------

    result = (
        result
        .sort_values(
            by=[
                "mmsi",
                "timestamp",
            ]
        )
        .reset_index(drop=True)
    )

    # --------------------------------------------------
    # 4. Previous point within each vessel
    # --------------------------------------------------

    grouped = result.groupby(
        "mmsi",
        sort=False,
    )

    previous_lat = grouped[
        "lat"
    ].shift(1)

    previous_lon = grouped[
        "lon"
    ].shift(1)

    # --------------------------------------------------
    # 5. Haversine segment distance
    # --------------------------------------------------

    lat1 = np.deg2rad(
        previous_lat
    )

    lon1 = np.deg2rad(
        previous_lon
    )

    lat2 = np.deg2rad(
        result["lat"]
    )

    lon2 = np.deg2rad(
        result["lon"]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2.0) ** 2
    )

    # Numerical safety for floating-point rounding.
    a = np.clip(
        a,
        0.0,
        1.0,
    )

    c = 2.0 * np.arctan2(
        np.sqrt(a),
        np.sqrt(1.0 - a),
    )

    result[
        "segment_distance_km"
    ] = EARTH_RADIUS_KM * c

    # --------------------------------------------------
    # 6. Time gap within each vessel
    # --------------------------------------------------

    result[
        "time_gap_s"
    ] = (
        grouped["timestamp"]
        .diff()
        .dt.total_seconds()
    )

    # --------------------------------------------------
    # 7. First point of every vessel
    # --------------------------------------------------

    first_point_mask = (
        grouped.cumcount() == 0
    )

    result.loc[
        first_point_mask,
        "segment_distance_km",
    ] = 0.0

    result.loc[
        first_point_mask,
        "time_gap_s",
    ] = 0.0

    # --------------------------------------------------
    # 8. Implied speed
    # --------------------------------------------------

    result[
        "implied_speed_kmh"
    ] = np.where(
        result["time_gap_s"] > 0,
        (
            result[
                "segment_distance_km"
            ]
            / (
                result[
                    "time_gap_s"
                ]
                / 3600.0
            )
        ),
        np.nan,
    )

    # 1 knot = 1.852 km/h
    result[
        "implied_speed_knots"
    ] = (
        result[
            "implied_speed_kmh"
        ]
        / 1.852
    )

    return result


def add_multi_vessel_trajectory_features(
    input_dir: str | Path,
    output_dir: str | Path,
) -> dict:
    """
    Add trajectory features to a cleaned multi-file AIS dataset.

    Important assumption:
    Every MMSI must exist in exactly one input Parquet part.
    This is guaranteed by the preceding MMSI-bucket cleaning
    pipeline and is verified again before processing.

    Each Parquet part is processed independently, which prevents
    the full multi-million-row dataset from being loaded into
    memory at once.

    Parameters
    ----------
    input_dir:
        Directory containing cleaned part-*.parquet files.

    output_dir:
        Directory for trajectory-feature Parquet files.

    Returns
    -------
    dict
        Dataset-level trajectory feature summary.
    """

    input_dir = Path(
        input_dir
    )

    output_dir = Path(
        output_dir
    )

    # --------------------------------------------------
    # 1. Validate input
    # --------------------------------------------------

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: "
            f"{input_dir}"
        )

    input_files = sorted(
        input_dir.glob(
            "part-*.parquet"
        )
    )

    if not input_files:
        raise FileNotFoundError(
            "No part-*.parquet files found in "
            f"{input_dir}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    existing_output_files = list(
        output_dir.glob(
            "part-*.parquet"
        )
    )

    if existing_output_files:
        raise FileExistsError(
            f"Output directory already contains "
            f"{len(existing_output_files)} "
            f"Parquet files: {output_dir}"
        )

    # --------------------------------------------------
    # 2. Dataset-level counters
    # --------------------------------------------------

    total_input_rows = 0
    total_output_rows = 0

    input_mmsi = set()
    output_mmsi = set()

    seen_input_mmsi = set()

    negative_time_gap_rows = 0
    zero_time_gap_nonfirst_rows = 0
    positive_time_gap_rows = 0

    missing_distance_rows = 0
    missing_implied_speed_rows = 0

    output_file_count = 0

    print(
        "=== MULTI-VESSEL TRAJECTORY FEATURES ==="
    )

    print(
        f"Input files  = "
        f"{len(input_files):,}"
    )

    print(
        f"Input dir    = "
        f"{input_dir}"
    )

    print(
        f"Output dir   = "
        f"{output_dir}"
    )

    print()

    # --------------------------------------------------
    # 3. Process one complete MMSI partition at a time
    # --------------------------------------------------

    for file_number, input_file in enumerate(
        input_files,
        start=1,
    ):

        df = pd.read_parquet(
            input_file
        )

        missing_columns = (
            REQUIRED_TRAJECTORY_COLUMNS
            - set(df.columns)
        )

        if missing_columns:
            raise ValueError(
                f"{input_file.name} is missing "
                f"trajectory columns: "
                f"{sorted(missing_columns)}"
            )

        input_rows = len(
            df
        )

        total_input_rows += (
            input_rows
        )

        part_mmsi = set(
            pd.to_numeric(
                df["mmsi"],
                errors="coerce",
            )
            .dropna()
            .astype("int64")
            .unique()
            .tolist()
        )

        # --------------------------------------------------
        # Verify MMSI partition assumption
        # --------------------------------------------------

        overlapping_mmsi = (
            seen_input_mmsi
            & part_mmsi
        )

        if overlapping_mmsi:
            sample = sorted(
                overlapping_mmsi
            )[:10]

            raise RuntimeError(
                "MMSI partition assumption failed. "
                "At least one vessel exists in more "
                "than one input Parquet part. "
                f"Sample MMSI: {sample}"
            )

        seen_input_mmsi.update(
            part_mmsi
        )

        input_mmsi.update(
            part_mmsi
        )

        # --------------------------------------------------
        # Add trajectory features
        # --------------------------------------------------

        featured_df = (
            add_trajectory_features(
                df
            )
        )

        if len(featured_df) != input_rows:
            raise RuntimeError(
                f"Row count changed while adding "
                f"trajectory features to "
                f"{input_file.name}."
            )

        # --------------------------------------------------
        # Feature integrity checks
        # --------------------------------------------------

        missing_feature_columns = (
            set(
                TRAJECTORY_FEATURE_COLUMNS
            )
            - set(
                featured_df.columns
            )
        )

        if missing_feature_columns:
            raise RuntimeError(
                "Trajectory feature columns "
                "were not created: "
                f"{sorted(missing_feature_columns)}"
            )

        featured_part_mmsi = set(
            featured_df["mmsi"]
            .dropna()
            .astype("int64")
            .unique()
            .tolist()
        )

        if featured_part_mmsi != part_mmsi:
            raise RuntimeError(
                f"MMSI set changed while processing "
                f"{input_file.name}."
            )

        output_mmsi.update(
            featured_part_mmsi
        )

        # --------------------------------------------------
        # Time-gap diagnostics
        # --------------------------------------------------

        first_point_mask = (
            featured_df
            .groupby(
                "mmsi",
                sort=False,
            )
            .cumcount()
            == 0
        )

        negative_time_gap_rows += int(
            (
                featured_df[
                    "time_gap_s"
                ]
                < 0
            ).sum()
        )

        zero_time_gap_nonfirst_rows += int(
            (
                (
                    featured_df[
                        "time_gap_s"
                    ]
                    == 0
                )
                & ~first_point_mask
            ).sum()
        )

        positive_time_gap_rows += int(
            (
                featured_df[
                    "time_gap_s"
                ]
                > 0
            ).sum()
        )

        missing_distance_rows += int(
            featured_df[
                "segment_distance_km"
            ]
            .isna()
            .sum()
        )

        missing_implied_speed_rows += int(
            featured_df[
                "implied_speed_knots"
            ]
            .isna()
            .sum()
        )

        # Negative time gaps should be impossible
        # after sorting each MMSI trajectory.
        if (
            featured_df[
                "time_gap_s"
            ]
            < 0
        ).any():
            raise RuntimeError(
                f"Negative time gap detected in "
                f"{input_file.name}."
            )

        # --------------------------------------------------
        # Write output
        # --------------------------------------------------

        output_path = (
            output_dir
            / input_file.name
        )

        featured_df.to_parquet(
            output_path,
            index=False,
            engine="pyarrow",
            compression="snappy",
        )

        output_rows = len(
            featured_df
        )

        total_output_rows += (
            output_rows
        )

        output_file_count += 1

        print(
            f"Part "
            f"{file_number:02d}/"
            f"{len(input_files):02d} | "
            f"{input_file.name} | "
            f"rows = {input_rows:,} | "
            f"MMSI = {len(part_mmsi):,}"
        )

        del df
        del featured_df

    # --------------------------------------------------
    # 4. Dataset-level integrity
    # --------------------------------------------------

    row_count_consistent = (
        total_input_rows
        == total_output_rows
    )

    mmsi_consistent = (
        input_mmsi
        == output_mmsi
    )

    output_files = sorted(
        output_dir.glob(
            "part-*.parquet"
        )
    )

    if len(output_files) != len(
        input_files
    ):
        raise RuntimeError(
            "Input/output Parquet file count "
            "does not match."
        )

    parquet_files = [
        pq.ParquetFile(
            file
        )
        for file in output_files
    ]

    metadata_rows = sum(
        parquet_file.metadata.num_rows
        for parquet_file in parquet_files
    )

    metadata_row_count_consistent = (
        metadata_rows
        == total_output_rows
    )

    schemas = [
        parquet_file.schema_arrow
        for parquet_file in parquet_files
    ]

    schema_consistent = all(
        schema == schemas[0]
        for schema in schemas
    )

    if not row_count_consistent:
        raise RuntimeError(
            "Trajectory feature processing "
            "changed the dataset row count."
        )

    if not mmsi_consistent:
        raise RuntimeError(
            "Trajectory feature processing "
            "changed the dataset MMSI set."
        )

    if not metadata_row_count_consistent:
        raise RuntimeError(
            "Output row count does not match "
            "Parquet metadata."
        )

    if not schema_consistent:
        raise RuntimeError(
            "Trajectory Parquet files have "
            "inconsistent schemas."
        )

    # --------------------------------------------------
    # 5. Save summary
    # --------------------------------------------------

    summary = {
        "input_files": len(
            input_files
        ),
        "output_files": len(
            output_files
        ),
        "input_rows": (
            total_input_rows
        ),
        "output_rows": (
            total_output_rows
        ),
        "input_mmsi": len(
            input_mmsi
        ),
        "output_mmsi": len(
            output_mmsi
        ),
        "negative_time_gap_rows": (
            negative_time_gap_rows
        ),
        "zero_time_gap_nonfirst_rows": (
            zero_time_gap_nonfirst_rows
        ),
        "positive_time_gap_rows": (
            positive_time_gap_rows
        ),
        "missing_segment_distance_rows": (
            missing_distance_rows
        ),
        "missing_implied_speed_rows": (
            missing_implied_speed_rows
        ),
        "row_count_consistent": (
            row_count_consistent
        ),
        "mmsi_consistent": (
            mmsi_consistent
        ),
        "metadata_row_count_consistent": (
            metadata_row_count_consistent
        ),
        "schema_consistent": (
            schema_consistent
        ),
    }

    summary_path = (
        output_dir
        / "trajectory_features_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    # --------------------------------------------------
    # 6. Final report
    # --------------------------------------------------

    print()

    print(
        "=== TRAJECTORY FEATURES COMPLETE ==="
    )

    print(
        f"Input rows                  = "
        f"{total_input_rows:,}"
    )

    print(
        f"Output rows                 = "
        f"{total_output_rows:,}"
    )

    print(
        f"Input MMSI                  = "
        f"{len(input_mmsi):,}"
    )

    print(
        f"Output MMSI                 = "
        f"{len(output_mmsi):,}"
    )

    print(
        f"Positive time-gap rows      = "
        f"{positive_time_gap_rows:,}"
    )

    print(
        f"Zero-gap non-first rows     = "
        f"{zero_time_gap_nonfirst_rows:,}"
    )

    print(
        f"Negative time-gap rows      = "
        f"{negative_time_gap_rows:,}"
    )

    print(
        f"Missing segment distance    = "
        f"{missing_distance_rows:,}"
    )

    print(
        f"Missing implied speed       = "
        f"{missing_implied_speed_rows:,}"
    )

    print(
        f"Output Parquet files        = "
        f"{len(output_files):,}"
    )

    print(
        f"Row count consistent        = "
        f"{row_count_consistent}"
    )

    print(
        f"MMSI consistent             = "
        f"{mmsi_consistent}"
    )

    print(
        f"Schema consistent           = "
        f"{schema_consistent}"
    )

    print(
        f"Metadata rows consistent    = "
        f"{metadata_row_count_consistent}"
    )

    print(
        f"Summary                     = "
        f"{summary_path}"
    )

    print(
        f"Output                      = "
        f"{output_dir}"
    )

    return summary