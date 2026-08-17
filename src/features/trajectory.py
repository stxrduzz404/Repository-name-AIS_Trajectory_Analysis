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
def build_trajectory_quality_statistics(
    input_dir: str | Path,
    output_path: str | Path,
) -> pd.DataFrame:
    """
    Build one-row-per-vessel trajectory quality statistics
    from the multi-file trajectory feature dataset.

    This function does NOT filter vessels.
    It only measures trajectory quality for later analysis.

    Parameters
    ----------
    input_dir:
        Directory containing trajectory-feature part-*.parquet files.

    output_path:
        CSV path for per-vessel trajectory quality statistics.

    Returns
    -------
    pd.DataFrame
        One row per MMSI.
    """

    input_dir = Path(input_dir)
    output_path = Path(output_path)

    # --------------------------------------------------
    # 1. Validate input
    # --------------------------------------------------

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: {input_dir}"
        )

    input_files = sorted(
        input_dir.glob("part-*.parquet")
    )

    if not input_files:
        raise FileNotFoundError(
            f"No part-*.parquet files found in {input_dir}"
        )

    required_columns = {
        "mmsi",
        "timestamp",
        "sog",
        "cog",
        "heading",
        "transceiver_class",
        "segment_distance_km",
        "time_gap_s",
        "implied_speed_knots",
    }

    vessel_statistics = []

    seen_mmsi = set()

    total_rows = 0

    print(
        "=== TRAJECTORY QUALITY STATISTICS ==="
    )
    print(
        f"Input files = {len(input_files):,}"
    )
    print(
        f"Input dir   = {input_dir}"
    )
    print()

    # --------------------------------------------------
    # 2. Process one trajectory partition at a time
    # --------------------------------------------------

    for file_number, input_file in enumerate(
        input_files,
        start=1,
    ):
        df = pd.read_parquet(
            input_file
        )

        missing_columns = (
            required_columns
            - set(df.columns)
        )

        if missing_columns:
            raise ValueError(
                f"{input_file.name} is missing columns: "
                f"{sorted(missing_columns)}"
            )

        total_rows += len(df)

        # ----------------------------------------------
        # MMSI integrity
        # ----------------------------------------------

        part_mmsi = set(
            df["mmsi"]
            .dropna()
            .astype("int64")
            .unique()
            .tolist()
        )

        overlapping_mmsi = (
            seen_mmsi
            & part_mmsi
        )

        if overlapping_mmsi:
            sample = sorted(
                overlapping_mmsi
            )[:10]

            raise RuntimeError(
                "At least one MMSI appears in "
                "multiple trajectory parts. "
                f"Sample: {sample}"
            )

        seen_mmsi.update(
            part_mmsi
        )

        # ----------------------------------------------
        # Transceiver class integrity
        # ----------------------------------------------

        class_counts = (
            df
            .groupby("mmsi")[
                "transceiver_class"
            ]
            .nunique(
                dropna=False
            )
        )

        if (
            class_counts > 1
        ).any():
            raise RuntimeError(
                f"Mixed transceiver class detected "
                f"in {input_file.name}."
            )

        # ----------------------------------------------
        # Identify first point and real segments
        # ----------------------------------------------

        first_point_mask = (
            df
            .groupby(
                "mmsi",
                sort=False,
            )
            .cumcount()
            .eq(0)
        )

        segment_df = df.loc[
            ~first_point_mask
        ].copy()

        positive_gap_df = (
            segment_df.loc[
                segment_df[
                    "time_gap_s"
                ] > 0
            ]
        )

        valid_speed_df = (
            segment_df.loc[
                segment_df[
                    "implied_speed_knots"
                ].notna()
            ]
        )

        # ----------------------------------------------
        # Basic vessel statistics
        # ----------------------------------------------

        stats = (
            df
            .groupby(
                "mmsi",
                sort=False,
            )
            .agg(
                point_count=(
                    "mmsi",
                    "size",
                ),
                first_timestamp=(
                    "timestamp",
                    "min",
                ),
                last_timestamp=(
                    "timestamp",
                    "max",
                ),
                transceiver_class=(
                    "transceiver_class",
                    "first",
                ),
                valid_sog_count=(
                    "sog",
                    "count",
                ),
                valid_cog_count=(
                    "cog",
                    "count",
                ),
                valid_heading_count=(
                    "heading",
                    "count",
                ),
                total_distance_km=(
                    "segment_distance_km",
                    "sum",
                ),
            )
        )

        stats[
            "observation_minutes"
        ] = (
            (
                stats[
                    "last_timestamp"
                ]
                - stats[
                    "first_timestamp"
                ]
            )
            .dt.total_seconds()
            / 60.0
        )

        stats[
            "segment_count"
        ] = (
            stats[
                "point_count"
            ]
            - 1
        )

        # ----------------------------------------------
        # Navigation-data availability
        # ----------------------------------------------

        stats[
            "valid_sog_ratio"
        ] = (
            stats[
                "valid_sog_count"
            ]
            / stats[
                "point_count"
            ]
        )

        stats[
            "valid_cog_ratio"
        ] = (
            stats[
                "valid_cog_count"
            ]
            / stats[
                "point_count"
            ]
        )

        stats[
            "valid_heading_ratio"
        ] = (
            stats[
                "valid_heading_count"
            ]
            / stats[
                "point_count"
            ]
        )

        # ----------------------------------------------
        # Time-gap statistics
        # ----------------------------------------------

        positive_gap_stats = (
            positive_gap_df
            .groupby("mmsi")[
                "time_gap_s"
            ]
            .agg(
                positive_gap_count="count",
                median_time_gap_s="median",
                p95_time_gap_s=(
                    lambda x:
                    x.quantile(0.95)
                ),
                max_time_gap_s="max",
            )
        )

        stats = stats.join(
            positive_gap_stats,
            how="left",
        )

        zero_gap_count = (
            segment_df.loc[
                segment_df[
                    "time_gap_s"
                ] == 0
            ]
            .groupby("mmsi")
            .size()
            .rename(
                "zero_gap_count"
            )
        )

        stats = stats.join(
            zero_gap_count,
            how="left",
        )

        # ----------------------------------------------
        # Gap threshold counts
        # Descriptive only — NOT filtering thresholds.
        # ----------------------------------------------

        gap_thresholds = [
            30,
            60,
            180,
            300,
            600,
        ]

        for threshold in gap_thresholds:

            column_name = (
                f"gap_gt_{threshold}s_count"
            )

            counts = (
                segment_df.loc[
                    segment_df[
                        "time_gap_s"
                    ] > threshold
                ]
                .groupby("mmsi")
                .size()
                .rename(
                    column_name
                )
            )

            stats = stats.join(
                counts,
                how="left",
            )

        # ----------------------------------------------
        # Segment-distance statistics
        # ----------------------------------------------

        distance_stats = (
            segment_df
            .groupby("mmsi")[
                "segment_distance_km"
            ]
            .agg(
                median_segment_distance_km=(
                    "median"
                ),
                p95_segment_distance_km=(
                    lambda x:
                    x.quantile(0.95)
                ),
                max_segment_distance_km=(
                    "max"
                ),
            )
        )

        stats = stats.join(
            distance_stats,
            how="left",
        )

        zero_distance_count = (
            segment_df.loc[
                segment_df[
                    "segment_distance_km"
                ] == 0
            ]
            .groupby("mmsi")
            .size()
            .rename(
                "zero_distance_segment_count"
            )
        )

        stats = stats.join(
            zero_distance_count,
            how="left",
        )

        # ----------------------------------------------
        # Implied-speed statistics
        # ----------------------------------------------

        speed_stats = (
            valid_speed_df
            .groupby("mmsi")[
                "implied_speed_knots"
            ]
            .agg(
                valid_implied_speed_count=(
                    "count"
                ),
                median_implied_speed_knots=(
                    "median"
                ),
                p95_implied_speed_knots=(
                    lambda x:
                    x.quantile(0.95)
                ),
                p99_implied_speed_knots=(
                    lambda x:
                    x.quantile(0.99)
                ),
                max_implied_speed_knots=(
                    "max"
                ),
            )
        )

        stats = stats.join(
            speed_stats,
            how="left",
        )

        # Descriptive speed bins only.
        speed_thresholds = [
            30,
            50,
            100,
        ]

        for threshold in speed_thresholds:

            column_name = (
                f"implied_speed_gt_"
                f"{threshold}kn_count"
            )

            counts = (
                valid_speed_df.loc[
                    valid_speed_df[
                        "implied_speed_knots"
                    ] > threshold
                ]
                .groupby("mmsi")
                .size()
                .rename(
                    column_name
                )
            )

            stats = stats.join(
                counts,
                how="left",
            )

        # ----------------------------------------------
        # Fill count columns
        # ----------------------------------------------

        count_columns = [
            "positive_gap_count",
            "zero_gap_count",
            "gap_gt_30s_count",
            "gap_gt_60s_count",
            "gap_gt_180s_count",
            "gap_gt_300s_count",
            "gap_gt_600s_count",
            "zero_distance_segment_count",
            "valid_implied_speed_count",
            "implied_speed_gt_30kn_count",
            "implied_speed_gt_50kn_count",
            "implied_speed_gt_100kn_count",
        ]

        for column in count_columns:
            if column in stats.columns:
                stats[column] = (
                    stats[column]
                    .fillna(0)
                    .astype("int64")
                )

        # ----------------------------------------------
        # Ratios
        # ----------------------------------------------

        segment_denominator = (
            stats[
                "segment_count"
            ]
            .replace(
                0,
                np.nan,
            )
        )

        for threshold in gap_thresholds:

            stats[
                f"gap_gt_{threshold}s_ratio"
            ] = (
                stats[
                    f"gap_gt_{threshold}s_count"
                ]
                / segment_denominator
            )

        stats[
            "zero_gap_ratio"
        ] = (
            stats[
                "zero_gap_count"
            ]
            / segment_denominator
        )

        stats[
            "zero_distance_segment_ratio"
        ] = (
            stats[
                "zero_distance_segment_count"
            ]
            / segment_denominator
        )

        speed_denominator = (
            stats[
                "valid_implied_speed_count"
            ]
            .replace(
                0,
                np.nan,
            )
        )

        for threshold in speed_thresholds:

            stats[
                f"implied_speed_gt_"
                f"{threshold}kn_ratio"
            ] = (
                stats[
                    f"implied_speed_gt_"
                    f"{threshold}kn_count"
                ]
                / speed_denominator
            )

        # ----------------------------------------------
        # Restore MMSI as normal column
        # ----------------------------------------------

        stats = (
            stats
            .reset_index()
        )

        vessel_statistics.append(
            stats
        )

        print(
            f"Part "
            f"{file_number:02d}/"
            f"{len(input_files):02d} | "
            f"{input_file.name} | "
            f"rows = {len(df):,} | "
            f"MMSI = {len(stats):,}"
        )

        del df
        del segment_df
        del positive_gap_df
        del valid_speed_df
        del stats

    # --------------------------------------------------
    # 3. Combine vessel statistics
    # --------------------------------------------------

    result = pd.concat(
        vessel_statistics,
        ignore_index=True,
    )

    result = (
        result
        .sort_values(
            by="mmsi"
        )
        .reset_index(
            drop=True
        )
    )

    # --------------------------------------------------
    # 4. Final integrity checks
    # --------------------------------------------------

    if result[
        "mmsi"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate MMSI detected in "
            "trajectory quality table."
        )

    if len(result) != len(
        seen_mmsi
    ):
        raise RuntimeError(
            "Trajectory quality table MMSI "
            "count does not match input dataset."
        )

    point_count_total = int(
        result[
            "point_count"
        ].sum()
    )

    if point_count_total != total_rows:
        raise RuntimeError(
            "Trajectory quality point counts "
            "do not match input row count."
        )

    # --------------------------------------------------
    # 5. Save CSV
    # --------------------------------------------------

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        output_path,
        index=False,
    )

    # --------------------------------------------------
    # 6. Final report
    # --------------------------------------------------

    class_a_count = int(
        (
            result[
                "transceiver_class"
            ]
            == "A"
        ).sum()
    )

    class_b_count = int(
        (
            result[
                "transceiver_class"
            ]
            == "B"
        ).sum()
    )

    print()
    print(
        "=== TRAJECTORY QUALITY STATISTICS COMPLETE ==="
    )
    print(
        f"Input rows       = {total_rows:,}"
    )
    print(
        f"Output vessels   = {len(result):,}"
    )
    print(
        f"Class A vessels  = {class_a_count:,}"
    )
    print(
        f"Class B vessels  = {class_b_count:,}"
    )
    print(
        f"Point count sum  = {point_count_total:,}"
    )
    print(
        f"Columns          = {len(result.columns):,}"
    )
    print(
        f"Output           = {output_path}"
    )

    return result
def segment_research_trajectories_v1(
    input_dir: str | Path,
    output_dir: str | Path,
    segment_statistics_path: str | Path,
    class_a_gap_s: float = 600.0,
    class_b_gap_s: float = 1800.0,
) -> dict:
    """
    Split research vessel trajectories into continuous segments.

    Segmentation v1:
    - Class A: start a new segment when time_gap_s > 600 s
    - Class B: start a new segment when time_gap_s > 1800 s

    No vessel or AIS point is removed in this stage.

    The first point of every new segment has its cross-segment
    trajectory features reset:
    - segment_distance_km = 0
    - time_gap_s = 0
    - implied_speed_kmh = NaN
    - implied_speed_knots = NaN

    The original long gap that caused a split is retained in
    gap_before_segment_s.
    """

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    segment_statistics_path = Path(
        segment_statistics_path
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
        input_dir.glob("part-*.parquet")
    )

    if not input_files:
        raise FileNotFoundError(
            f"No part-*.parquet files found in "
            f"{input_dir}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    existing_files = list(
        output_dir.glob("part-*.parquet")
    )

    if existing_files:
        raise FileExistsError(
            f"Output directory already contains "
            f"{len(existing_files)} Parquet files."
        )

    required_columns = {
        "mmsi",
        "timestamp",
        "transceiver_class",
        "segment_distance_km",
        "time_gap_s",
        "implied_speed_kmh",
        "implied_speed_knots",
    }

    total_input_rows = 0
    total_output_rows = 0

    total_long_gap_splits = 0
    class_a_splits = 0
    class_b_splits = 0

    input_mmsi = set()
    output_mmsi = set()

    segment_statistics = []

    print(
        "=== TRAJECTORY SEGMENTATION V1 ==="
    )

    print(
        f"Input files       = "
        f"{len(input_files):,}"
    )

    print(
        f"Class A gap       = "
        f"{class_a_gap_s:.0f} s"
    )

    print(
        f"Class B gap       = "
        f"{class_b_gap_s:.0f} s"
    )

    print()

    # --------------------------------------------------
    # 2. Process each MMSI partition
    # --------------------------------------------------

    for file_number, input_file in enumerate(
        input_files,
        start=1,
    ):
        df = pd.read_parquet(
            input_file
        )

        missing_columns = (
            required_columns
            - set(df.columns)
        )

        if missing_columns:
            raise ValueError(
                f"{input_file.name} is missing: "
                f"{sorted(missing_columns)}"
            )

        total_input_rows += len(df)

        # Ensure chronological order.
        df = (
            df
            .sort_values(
                ["mmsi", "timestamp"]
            )
            .reset_index(drop=True)
        )

        part_mmsi = set(
            df["mmsi"]
            .dropna()
            .astype("int64")
            .unique()
            .tolist()
        )

        input_mmsi.update(
            part_mmsi
        )

        # --------------------------------------------------
        # 3. Determine class-specific gap threshold
        # --------------------------------------------------

        class_a_mask = (
            df["transceiver_class"]
            .eq("A")
        )

        class_b_mask = (
            df["transceiver_class"]
            .eq("B")
        )

        unknown_class_mask = ~(
            class_a_mask
            | class_b_mask
        )

        if unknown_class_mask.any():
            raise RuntimeError(
                f"Unexpected transceiver class "
                f"in {input_file.name}."
            )

        gap_threshold = np.where(
            class_a_mask,
            class_a_gap_s,
            class_b_gap_s,
        )

        # --------------------------------------------------
        # 4. Detect first points and long-gap boundaries
        # --------------------------------------------------

        first_vessel_point = (
            df
            .groupby(
                "mmsi",
                sort=False,
            )
            .cumcount()
            .eq(0)
        )

        long_gap_split = (
            ~first_vessel_point
            & (
                df["time_gap_s"]
                > gap_threshold
            )
        )

        part_a_splits = int(
            (
                long_gap_split
                & class_a_mask
            ).sum()
        )

        part_b_splits = int(
            (
                long_gap_split
                & class_b_mask
            ).sum()
        )

        class_a_splits += (
            part_a_splits
        )

        class_b_splits += (
            part_b_splits
        )

        total_long_gap_splits += int(
            long_gap_split.sum()
        )

        # Every vessel first point + every long gap
        # starts a new trajectory segment.
        segment_start_flag = (
            first_vessel_point
            | long_gap_split
        )

        # --------------------------------------------------
        # 5. Preserve the gap that caused segmentation
        # --------------------------------------------------

        df[
            "gap_before_segment_s"
        ] = np.where(
            long_gap_split,
            df["time_gap_s"],
            0.0,
        )

        df[
            "segment_start_flag"
        ] = segment_start_flag

        # --------------------------------------------------
        # 6. Assign segment number within each MMSI
        # --------------------------------------------------

        df[
            "segment_index"
        ] = (
            segment_start_flag
            .groupby(
                df["mmsi"]
            )
            .cumsum()
            .astype("int64")
        )

        df[
            "segment_id"
        ] = (
            df["mmsi"]
            .astype("int64")
            .astype(str)
            + "_"
            + df["segment_index"]
            .astype(str)
            .str.zfill(4)
        )

        # --------------------------------------------------
        # 7. Reset cross-segment trajectory features
        # --------------------------------------------------

        df.loc[
            segment_start_flag,
            "segment_distance_km",
        ] = 0.0

        df.loc[
            segment_start_flag,
            "time_gap_s",
        ] = 0.0

        df.loc[
            segment_start_flag,
            "implied_speed_kmh",
        ] = np.nan

        df.loc[
            segment_start_flag,
            "implied_speed_knots",
        ] = np.nan

        # --------------------------------------------------
        # 8. Verify no long gaps remain inside segments
        # --------------------------------------------------

        remaining_bad_gap = (
            (
                class_a_mask
                & (
                    df["time_gap_s"]
                    > class_a_gap_s
                )
            )
            |
            (
                class_b_mask
                & (
                    df["time_gap_s"]
                    > class_b_gap_s
                )
            )
        )

        if remaining_bad_gap.any():
            raise RuntimeError(
                f"Long gap remains inside a segment "
                f"in {input_file.name}."
            )

        # --------------------------------------------------
        # 9. Build per-segment statistics
        # --------------------------------------------------

        stats = (
            df
            .groupby(
                [
                    "mmsi",
                    "segment_index",
                    "segment_id",
                ],
                sort=False,
            )
            .agg(
                transceiver_class=(
                    "transceiver_class",
                    "first",
                ),
                segment_point_count=(
                    "mmsi",
                    "size",
                ),
                segment_start_timestamp=(
                    "timestamp",
                    "min",
                ),
                segment_end_timestamp=(
                    "timestamp",
                    "max",
                ),
                total_distance_km=(
                    "segment_distance_km",
                    "sum",
                ),
                median_time_gap_s=(
                    "time_gap_s",
                    "median",
                ),
                max_time_gap_s=(
                    "time_gap_s",
                    "max",
                ),
                gap_before_segment_s=(
                    "gap_before_segment_s",
                    "first",
                ),
            )
            .reset_index()
        )

        stats[
            "segment_duration_s"
        ] = (
            stats[
                "segment_end_timestamp"
            ]
            - stats[
                "segment_start_timestamp"
            ]
        ).dt.total_seconds()

        stats[
            "segment_duration_minutes"
        ] = (
            stats[
                "segment_duration_s"
            ]
            / 60.0
        )

        segment_statistics.append(
            stats
        )

        # --------------------------------------------------
        # 10. Save segmented trajectory part
        # --------------------------------------------------

        output_path = (
            output_dir
            / input_file.name
        )

        df.to_parquet(
            output_path,
            index=False,
            engine="pyarrow",
            compression="snappy",
        )

        total_output_rows += len(df)

        output_mmsi.update(
            df["mmsi"]
            .dropna()
            .astype("int64")
            .unique()
            .tolist()
        )

        print(
            f"Part "
            f"{file_number:02d}/"
            f"{len(input_files):02d} | "
            f"rows = {len(df):,} | "
            f"MMSI = {len(part_mmsi):,} | "
            f"splits = "
            f"{int(long_gap_split.sum()):,} | "
            f"segments = {len(stats):,}"
        )

        del df
        del stats

    # --------------------------------------------------
    # 11. Combine segment statistics
    # --------------------------------------------------

    segment_stats = pd.concat(
        segment_statistics,
        ignore_index=True,
    )

    segment_count = len(
        segment_stats
    )

    expected_segment_count = (
        len(input_mmsi)
        + total_long_gap_splits
    )

    point_count_sum = int(
        segment_stats[
            "segment_point_count"
        ].sum()
    )

    # --------------------------------------------------
    # 12. Integrity checks
    # --------------------------------------------------

    if total_input_rows != total_output_rows:
        raise RuntimeError(
            "Segmentation changed row count."
        )

    if input_mmsi != output_mmsi:
        raise RuntimeError(
            "Segmentation changed MMSI set."
        )

    if (
        segment_count
        != expected_segment_count
    ):
        raise RuntimeError(
            "Segment-count accounting failed."
        )

    if (
        point_count_sum
        != total_output_rows
    ):
        raise RuntimeError(
            "Segment point-count accounting failed."
        )

    if segment_stats[
        "segment_id"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate segment_id detected."
        )

    # --------------------------------------------------
    # 13. Save segment statistics
    # --------------------------------------------------

    segment_statistics_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    segment_stats.to_csv(
        segment_statistics_path,
        index=False,
    )

    # --------------------------------------------------
    # 14. Parquet integrity
    # --------------------------------------------------

    output_files = sorted(
        output_dir.glob(
            "part-*.parquet"
        )
    )

    parquet_files = [
        pq.ParquetFile(file)
        for file in output_files
    ]

    metadata_rows = sum(
        file.metadata.num_rows
        for file in parquet_files
    )

    schemas = [
        file.schema_arrow
        for file in parquet_files
    ]

    schema_consistent = all(
        schema == schemas[0]
        for schema in schemas
    )

    metadata_consistent = (
        metadata_rows
        == total_output_rows
    )

    if not schema_consistent:
        raise RuntimeError(
            "Segmented Parquet schema "
            "is inconsistent."
        )

    if not metadata_consistent:
        raise RuntimeError(
            "Segmented Parquet metadata "
            "row count is inconsistent."
        )

    # --------------------------------------------------
    # 15. Save summary
    # --------------------------------------------------

    summary = {
        "input_rows": total_input_rows,
        "output_rows": total_output_rows,
        "input_mmsi": len(input_mmsi),
        "output_mmsi": len(output_mmsi),
        "class_a_gap_threshold_s": (
            class_a_gap_s
        ),
        "class_b_gap_threshold_s": (
            class_b_gap_s
        ),
        "class_a_long_gap_splits": (
            class_a_splits
        ),
        "class_b_long_gap_splits": (
            class_b_splits
        ),
        "total_long_gap_splits": (
            total_long_gap_splits
        ),
        "segments": segment_count,
        "segment_point_count_sum": (
            point_count_sum
        ),
        "schema_consistent": (
            schema_consistent
        ),
        "metadata_consistent": (
            metadata_consistent
        ),
    }

    summary_path = (
        output_dir
        / "segmentation_summary.json"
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
    # 16. Report
    # --------------------------------------------------

    print()

    print(
        "=== TRAJECTORY SEGMENTATION V1 COMPLETE ==="
    )

    print(
        f"Input rows               = "
        f"{total_input_rows:,}"
    )

    print(
        f"Output rows              = "
        f"{total_output_rows:,}"
    )

    print(
        f"Input MMSI               = "
        f"{len(input_mmsi):,}"
    )

    print(
        f"Output MMSI              = "
        f"{len(output_mmsi):,}"
    )

    print(
        f"Class A long-gap splits  = "
        f"{class_a_splits:,}"
    )

    print(
        f"Class B long-gap splits  = "
        f"{class_b_splits:,}"
    )

    print(
        f"Total long-gap splits    = "
        f"{total_long_gap_splits:,}"
    )

    print(
        f"Trajectory segments      = "
        f"{segment_count:,}"
    )

    print(
        f"Segment point-count sum  = "
        f"{point_count_sum:,}"
    )

    print(
        f"Output Parquet files     = "
        f"{len(output_files):,}"
    )

    print(
        f"Schema consistent        = "
        f"{schema_consistent}"
    )

    print(
        f"Metadata consistent      = "
        f"{metadata_consistent}"
    )

    print(
        f"Segment statistics      = "
        f"{segment_statistics_path}"
    )

    print(
        f"Output                   = "
        f"{output_dir}"
    )

    return summary
def build_model_eligible_segment_dataset_v1(
    input_dir: str | Path,
    segment_statistics_path: str | Path,
    output_dir: str | Path,
    eligible_statistics_path: str | Path,
    excluded_statistics_path: str | Path,
    min_points: int = 20,
) -> dict:
    """
    Build the model-eligible trajectory segment dataset v1.

    Rule:
    - Keep trajectory segments with at least min_points AIS points.

    No filtering is performed on movement distance, duration,
    stationary behavior, vessel class, or navigation behavior.
    """

    input_dir = Path(input_dir)
    segment_statistics_path = Path(
        segment_statistics_path
    )
    output_dir = Path(output_dir)
    eligible_statistics_path = Path(
        eligible_statistics_path
    )
    excluded_statistics_path = Path(
        excluded_statistics_path
    )

    if min_points < 2:
        raise ValueError(
            "min_points must be at least 2."
        )

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: "
            f"{input_dir}"
        )

    if not segment_statistics_path.exists():
        raise FileNotFoundError(
            f"Segment statistics not found: "
            f"{segment_statistics_path}"
        )

    input_files = sorted(
        input_dir.glob("part-*.parquet")
    )

    if not input_files:
        raise FileNotFoundError(
            "No part-*.parquet files found."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    existing_files = list(
        output_dir.glob("part-*.parquet")
    )

    if existing_files:
        raise FileExistsError(
            f"Output directory already contains "
            f"{len(existing_files)} Parquet files."
        )

    # --------------------------------------------------
    # 1. Select eligible segments
    # --------------------------------------------------

    segment_stats = pd.read_csv(
        segment_statistics_path
    )

    required_columns = {
        "segment_id",
        "mmsi",
        "segment_point_count",
        "transceiver_class",
    }

    missing_columns = (
        required_columns
        - set(segment_stats.columns)
    )

    if missing_columns:
        raise ValueError(
            "Segment statistics missing columns: "
            f"{sorted(missing_columns)}"
        )

    segment_stats[
        "model_eligible_v1"
    ] = (
        segment_stats[
            "segment_point_count"
        ]
        >= min_points
    )

    eligible_stats = (
        segment_stats.loc[
            segment_stats[
                "model_eligible_v1"
            ]
        ]
        .copy()
    )

    excluded_stats = (
        segment_stats.loc[
            ~segment_stats[
                "model_eligible_v1"
            ]
        ]
        .copy()
    )

    eligible_segment_ids = set(
        eligible_stats[
            "segment_id"
        ].astype(str)
    )

    eligible_statistics_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    excluded_statistics_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    eligible_stats.to_csv(
        eligible_statistics_path,
        index=False,
    )

    excluded_stats.to_csv(
        excluded_statistics_path,
        index=False,
    )

    # --------------------------------------------------
    # 2. Filter full segmented point dataset
    # --------------------------------------------------

    total_input_rows = 0
    total_output_rows = 0

    input_mmsi = set()
    output_mmsi = set()

    output_segment_ids = set()

    print(
        "=== MODEL-ELIGIBLE SEGMENT DATASET V1 ==="
    )

    print(
        f"Minimum points     = {min_points:,}"
    )

    print(
        f"Input segments     = "
        f"{len(segment_stats):,}"
    )

    print(
        f"Eligible segments  = "
        f"{len(eligible_stats):,}"
    )

    print(
        f"Excluded segments  = "
        f"{len(excluded_stats):,}"
    )

    print()

    for file_number, input_file in enumerate(
        input_files,
        start=1,
    ):
        df = pd.read_parquet(
            input_file
        )

        if "segment_id" not in df.columns:
            raise ValueError(
                f"{input_file.name} does not "
                f"contain segment_id."
            )

        total_input_rows += len(df)

        input_mmsi.update(
            df["mmsi"]
            .dropna()
            .astype("int64")
            .unique()
            .tolist()
        )

        kept = (
            df.loc[
                df["segment_id"]
                .astype(str)
                .isin(
                    eligible_segment_ids
                )
            ]
            .copy()
        )

        total_output_rows += len(
            kept
        )

        output_mmsi.update(
            kept["mmsi"]
            .dropna()
            .astype("int64")
            .unique()
            .tolist()
        )

        output_segment_ids.update(
            kept["segment_id"]
            .astype(str)
            .unique()
            .tolist()
        )

        output_path = (
            output_dir
            / input_file.name
        )

        kept.to_parquet(
            output_path,
            index=False,
            engine="pyarrow",
            compression="snappy",
        )

        print(
            f"Part "
            f"{file_number:02d}/"
            f"{len(input_files):02d} | "
            f"input = {len(df):,} | "
            f"kept = {len(kept):,}"
        )

        del df
        del kept

    # --------------------------------------------------
    # 3. Integrity checks
    # --------------------------------------------------

    if (
        output_segment_ids
        != eligible_segment_ids
    ):
        missing = (
            eligible_segment_ids
            - output_segment_ids
        )

        raise RuntimeError(
            "Eligible segment IDs missing "
            "from output. "
            f"Missing: {len(missing)}"
        )

    expected_output_rows = int(
        eligible_stats[
            "segment_point_count"
        ].sum()
    )

    if (
        total_output_rows
        != expected_output_rows
    ):
        raise RuntimeError(
            "Model-eligible row accounting "
            "failed."
        )

    output_files = sorted(
        output_dir.glob(
            "part-*.parquet"
        )
    )

    parquet_files = [
        pq.ParquetFile(file)
        for file in output_files
    ]

    metadata_rows = sum(
        file.metadata.num_rows
        for file in parquet_files
    )

    schemas = [
        file.schema_arrow
        for file in parquet_files
    ]

    schema_consistent = all(
        schema == schemas[0]
        for schema in schemas
    )

    metadata_consistent = (
        metadata_rows
        == total_output_rows
    )

    if not schema_consistent:
        raise RuntimeError(
            "Model dataset schema "
            "is inconsistent."
        )

    if not metadata_consistent:
        raise RuntimeError(
            "Model dataset metadata "
            "row count is inconsistent."
        )

    # --------------------------------------------------
    # 4. Report
    # --------------------------------------------------

    print()

    print(
        "=== MODEL-ELIGIBLE DATASET V1 COMPLETE ==="
    )

    print(
        f"Input rows             = "
        f"{total_input_rows:,}"
    )

    print(
        f"Output rows            = "
        f"{total_output_rows:,}"
    )

    print(
        f"Rows excluded          = "
        f"{total_input_rows-total_output_rows:,}"
    )

    print(
        f"Input segments         = "
        f"{len(segment_stats):,}"
    )

    print(
        f"Eligible segments      = "
        f"{len(eligible_stats):,}"
    )

    print(
        f"Excluded segments      = "
        f"{len(excluded_stats):,}"
    )

    print(
        f"Output MMSI            = "
        f"{len(output_mmsi):,}"
    )

    print(
        f"Output Parquet files   = "
        f"{len(output_files):,}"
    )

    print(
        f"Schema consistent      = "
        f"{schema_consistent}"
    )

    print(
        f"Metadata consistent    = "
        f"{metadata_consistent}"
    )

    print(
        f"Output                 = "
        f"{output_dir}"
    )

    return {
        "input_rows": total_input_rows,
        "output_rows": total_output_rows,
        "input_segments": len(
            segment_stats
        ),
        "eligible_segments": len(
            eligible_stats
        ),
        "excluded_segments": len(
            excluded_stats
        ),
        "output_mmsi": len(
            output_mmsi
        ),
    }
def build_segment_model_features_v1(
    input_dir: str | Path,
    output_path: str | Path,
) -> pd.DataFrame:
    """
    Build one-row-per-segment model features for anomaly detection.

    The output contains behavioral and trajectory features only.
    Raw absolute latitude / longitude are not used as model features,
    to reduce the chance that geographic location alone dominates
    anomaly detection.
    """

    input_dir = Path(input_dir)
    output_path = Path(output_path)

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: {input_dir}"
        )

    input_files = sorted(
        input_dir.glob("part-*.parquet")
    )

    if not input_files:
        raise FileNotFoundError(
            f"No part-*.parquet files found in {input_dir}"
        )

    required_columns = {
        "segment_id",
        "mmsi",
        "transceiver_class",
        "timestamp",
        "lat",
        "lon",
        "sog",
        "cog",
        "segment_distance_km",
        "time_gap_s",
        "implied_speed_knots",
        "segment_start_flag",
    }

    all_features = []

    total_rows = 0
    total_segments = 0

    print(
        "=== SEGMENT MODEL FEATURES V1 ==="
    )

    print(
        f"Input files = {len(input_files):,}"
    )

    print()

    for file_number, input_file in enumerate(
        input_files,
        start=1,
    ):
        df = pd.read_parquet(
            input_file
        )

        missing_columns = (
            required_columns
            - set(df.columns)
        )

        if missing_columns:
            raise ValueError(
                f"{input_file.name} missing columns: "
                f"{sorted(missing_columns)}"
            )

        total_rows += len(df)

        df = (
            df
            .sort_values(
                [
                    "segment_id",
                    "timestamp",
                ]
            )
            .reset_index(drop=True)
        )

        # --------------------------------------------------
        # 1. Previous COG inside the same segment
        # --------------------------------------------------

        grouped = df.groupby(
            "segment_id",
            sort=False,
        )

        previous_cog = (
            grouped["cog"]
            .shift(1)
        )

        valid_course_pair = (
            df["cog"].notna()
            & previous_cog.notna()
        )

        course_difference = (
            (
                df["cog"]
                - previous_cog
                + 180.0
            )
            % 360.0
            - 180.0
        ).abs()

        df[
            "_course_change_deg"
        ] = np.where(
            valid_course_pair,
            course_difference,
            np.nan,
        )

        # --------------------------------------------------
        # 2. Exclude segment-start rows from step metrics
        # --------------------------------------------------

        step_df = df.loc[
            ~df["segment_start_flag"]
        ].copy()

        # --------------------------------------------------
        # 3. Basic segment features
        # --------------------------------------------------

        stats = (
            df
            .groupby(
                "segment_id",
                sort=False,
            )
            .agg(
                mmsi=(
                    "mmsi",
                    "first",
                ),
                transceiver_class=(
                    "transceiver_class",
                    "first",
                ),
                segment_point_count=(
                    "segment_id",
                    "size",
                ),
                start_timestamp=(
                    "timestamp",
                    "min",
                ),
                end_timestamp=(
                    "timestamp",
                    "max",
                ),
                total_distance_km=(
                    "segment_distance_km",
                    "sum",
                ),
                median_sog_knots=(
                    "sog",
                    "median",
                ),
                p95_sog_knots=(
                    "sog",
                    lambda x:
                    x.quantile(0.95),
                ),
                max_sog_knots=(
                    "sog",
                    "max",
                ),
                valid_sog_count=(
                    "sog",
                    "count",
                ),
                valid_cog_count=(
                    "cog",
                    "count",
                ),
                median_course_change_deg=(
                    "_course_change_deg",
                    "median",
                ),
                p95_course_change_deg=(
                    "_course_change_deg",
                    lambda x:
                    x.quantile(0.95),
                ),
            )
        )

        stats[
            "segment_duration_minutes"
        ] = (
            (
                stats[
                    "end_timestamp"
                ]
                - stats[
                    "start_timestamp"
                ]
            )
            .dt.total_seconds()
            / 60.0
        )

        stats[
            "valid_sog_ratio"
        ] = (
            stats[
                "valid_sog_count"
            ]
            / stats[
                "segment_point_count"
            ]
        )

        stats[
            "valid_cog_ratio"
        ] = (
            stats[
                "valid_cog_count"
            ]
            / stats[
                "segment_point_count"
            ]
        )

        # --------------------------------------------------
        # 4. Step-level trajectory statistics
        # --------------------------------------------------

        step_stats = (
            step_df
            .groupby(
                "segment_id",
                sort=False,
            )
            .agg(
                median_time_gap_s=(
                    "time_gap_s",
                    "median",
                ),
                p95_time_gap_s=(
                    "time_gap_s",
                    lambda x:
                    x.quantile(0.95),
                ),
                max_time_gap_s=(
                    "time_gap_s",
                    "max",
                ),
                median_segment_distance_km=(
                    "segment_distance_km",
                    "median",
                ),
                p95_segment_distance_km=(
                    "segment_distance_km",
                    lambda x:
                    x.quantile(0.95),
                ),
                max_segment_distance_km=(
                    "segment_distance_km",
                    "max",
                ),
                median_implied_speed_knots=(
                    "implied_speed_knots",
                    "median",
                ),
                p95_implied_speed_knots=(
                    "implied_speed_knots",
                    lambda x:
                    x.quantile(0.95),
                ),
                p99_implied_speed_knots=(
                    "implied_speed_knots",
                    lambda x:
                    x.quantile(0.99),
                ),
                max_implied_speed_knots=(
                    "implied_speed_knots",
                    "max",
                ),
            )
        )

        stats = stats.join(
            step_stats,
            how="left",
        )

        # --------------------------------------------------
        # 5. Stationary ratio
        # --------------------------------------------------

        zero_distance = (
            step_df.loc[
                step_df[
                    "segment_distance_km"
                ]
                == 0
            ]
            .groupby(
                "segment_id"
            )
            .size()
            .rename(
                "zero_distance_count"
            )
        )

        stats = stats.join(
            zero_distance,
            how="left",
        )

        stats[
            "zero_distance_count"
        ] = (
            stats[
                "zero_distance_count"
            ]
            .fillna(0)
            .astype("int64")
        )

        step_count = (
            stats[
                "segment_point_count"
            ]
            - 1
        )

        stats[
            "zero_distance_ratio"
        ] = (
            stats[
                "zero_distance_count"
            ]
            / step_count
            .replace(
                0,
                np.nan,
            )
        )

        # --------------------------------------------------
        # 6. Start/end displacement
        # --------------------------------------------------

        endpoints = (
            df
            .groupby(
                "segment_id",
                sort=False,
            )
            .agg(
                start_lat=(
                    "lat",
                    "first",
                ),
                start_lon=(
                    "lon",
                    "first",
                ),
                end_lat=(
                    "lat",
                    "last",
                ),
                end_lon=(
                    "lon",
                    "last",
                ),
            )
        )

        lat1 = np.deg2rad(
            endpoints["start_lat"]
        )

        lon1 = np.deg2rad(
            endpoints["start_lon"]
        )

        lat2 = np.deg2rad(
            endpoints["end_lat"]
        )

        lon2 = np.deg2rad(
            endpoints["end_lon"]
        )

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        haversine_a = (
            np.sin(
                dlat / 2.0
            ) ** 2
            + np.cos(lat1)
            * np.cos(lat2)
            * np.sin(
                dlon / 2.0
            ) ** 2
        )

        haversine_a = np.clip(
            haversine_a,
            0.0,
            1.0,
        )

        haversine_c = (
            2.0
            * np.arctan2(
                np.sqrt(
                    haversine_a
                ),
                np.sqrt(
                    1.0
                    - haversine_a
                ),
            )
        )

        stats[
            "displacement_km"
        ] = (
            EARTH_RADIUS_KM
            * haversine_c
        )

        stats[
            "straightness_ratio"
        ] = np.where(
            stats[
                "total_distance_km"
            ]
            > 0,
            (
                stats[
                    "displacement_km"
                ]
                / stats[
                    "total_distance_km"
                ]
            ),
            0.0,
        )

        stats = (
            stats
            .reset_index()
        )

        all_features.append(
            stats
        )

        total_segments += len(
            stats
        )

        print(
            f"Part "
            f"{file_number:02d}/"
            f"{len(input_files):02d} | "
            f"rows = {len(df):,} | "
            f"segments = {len(stats):,}"
        )

        del df
        del step_df
        del stats

    # --------------------------------------------------
    # 7. Combine feature table
    # --------------------------------------------------

    result = pd.concat(
        all_features,
        ignore_index=True,
    )

    result = (
        result
        .sort_values(
            "segment_id"
        )
        .reset_index(drop=True)
    )

    # --------------------------------------------------
    # 8. Integrity
    # --------------------------------------------------

    if result[
        "segment_id"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate segment_id detected."
        )

    if len(result) != total_segments:
        raise RuntimeError(
            "Segment accounting failed."
        )

    point_count_sum = int(
        result[
            "segment_point_count"
        ].sum()
    )

    if point_count_sum != total_rows:
        raise RuntimeError(
            "Point accounting failed."
        )

    numeric_columns = (
        result
        .select_dtypes(
            include=[
                "number",
            ]
        )
        .columns
    )

    infinite_values = int(
        np.isinf(
            result[
                numeric_columns
            ].to_numpy(
                dtype=float
            )
        ).sum()
    )

    if infinite_values:
        raise RuntimeError(
            f"Infinite model feature values "
            f"detected: {infinite_values}"
        )

    # --------------------------------------------------
    # 9. Save
    # --------------------------------------------------

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        output_path,
        index=False,
    )

    print()

    print(
        "=== SEGMENT MODEL FEATURES V1 COMPLETE ==="
    )

    print(
        f"Input rows          = "
        f"{total_rows:,}"
    )

    print(
        f"Output segments     = "
        f"{len(result):,}"
    )

    print(
        f"Point count sum     = "
        f"{point_count_sum:,}"
    )

    print(
        f"Feature columns     = "
        f"{len(result.columns):,}"
    )

    print(
        f"Infinite values     = "
        f"{infinite_values:,}"
    )

    print(
        f"Output              = "
        f"{output_path}"
    )

    return result