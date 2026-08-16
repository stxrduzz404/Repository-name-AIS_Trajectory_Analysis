from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


REQUIRED_CLEANING_COLUMNS = {
    "timestamp",
    "mmsi",
    "lat",
    "lon",
    "sog",
    "cog",
}


def clean_ais_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """
    Clean AIS data using conservative rules.

    The input DataFrame must use the project standard schema.

    Cleaning rules:
    - Normalize core trajectory data types.
    - Remove exact duplicate rows.
    - Convert invalid / unavailable navigation values to NaN.
    - Remove rows without usable timestamp, MMSI, latitude, or longitude.
    - Remove rows with coordinates outside valid geographic ranges.
    - Sort by MMSI and timestamp.

    Duplicate timestamps with different row contents are NOT
    automatically removed.

    Parameters
    ----------
    df:
        AIS DataFrame using the project standard schema.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        Cleaned DataFrame and cleaning statistics.
    """

    # --------------------------------------------------
    # 1. Check required columns
    # --------------------------------------------------

    missing_columns = (
        REQUIRED_CLEANING_COLUMNS
        - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            "AIS data is missing cleaning columns: "
            f"{sorted(missing_columns)}"
        )

    result = df.copy()

    original_rows = len(result)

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

    numeric_columns = [
        "lat",
        "lon",
        "sog",
        "cog",
    ]

    if "heading" in result.columns:
        numeric_columns.append("heading")

    for column in numeric_columns:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    # --------------------------------------------------
    # 3. Remove exact duplicate rows
    # --------------------------------------------------

    exact_duplicates_removed = int(
        result.duplicated().sum()
    )

    result = (
        result
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # --------------------------------------------------
    # 4. Convert invalid navigation values to NaN
    # --------------------------------------------------

    # AIS SOG:
    # 102.3 knots means unavailable.
    # Values below 0 are also invalid.
    invalid_sog_mask = (
        result["sog"].notna()
        & (
            (result["sog"] < 0)
            | (result["sog"] >= 102.3)
        )
    )

    # AIS COG:
    # Valid range is 0 <= COG < 360 degrees.
    # 360 means unavailable.
    invalid_cog_mask = (
        result["cog"].notna()
        & (
            (result["cog"] < 0)
            | (result["cog"] >= 360)
        )
    )

    invalid_sog_replaced = int(
        invalid_sog_mask.sum()
    )

    invalid_cog_replaced = int(
        invalid_cog_mask.sum()
    )

    result.loc[
        invalid_sog_mask,
        "sog",
    ] = np.nan

    result.loc[
        invalid_cog_mask,
        "cog",
    ] = np.nan

    # AIS true heading:
    # Valid range is 0-359 degrees.
    # 511 means unavailable.
    if "heading" in result.columns:
        invalid_heading_mask = (
            result["heading"].notna()
            & (
                (result["heading"] < 0)
                | (result["heading"] >= 360)
            )
        )

        invalid_heading_replaced = int(
            invalid_heading_mask.sum()
        )

        result.loc[
            invalid_heading_mask,
            "heading",
        ] = np.nan

    else:
        invalid_heading_replaced = 0

    # --------------------------------------------------
    # 5. Remove unusable trajectory rows
    # --------------------------------------------------

    missing_key_mask = result[
        [
            "timestamp",
            "mmsi",
            "lat",
            "lon",
        ]
    ].isna().any(axis=1)

    missing_key_rows_removed = int(
        missing_key_mask.sum()
    )

    result = result.loc[
        ~missing_key_mask
    ].copy()

    # --------------------------------------------------
    # 6. Remove invalid coordinates
    # --------------------------------------------------

    invalid_coordinate_mask = (
        ~result["lat"].between(
            -90,
            90,
            inclusive="both",
        )
        | ~result["lon"].between(
            -180,
            180,
            inclusive="both",
        )
    )

    invalid_coordinate_rows_removed = int(
        invalid_coordinate_mask.sum()
    )

    result = result.loc[
        ~invalid_coordinate_mask
    ].copy()

    # --------------------------------------------------
    # 7. Sort cleaned trajectories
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
    # 8. Cleaning report
    # --------------------------------------------------

    report = {
        "original_rows": original_rows,
        "cleaned_rows": len(result),
        "rows_removed": (
            original_rows - len(result)
        ),
        "exact_duplicates_removed": (
            exact_duplicates_removed
        ),
        "missing_key_rows_removed": (
            missing_key_rows_removed
        ),
        "invalid_coordinate_rows_removed": (
            invalid_coordinate_rows_removed
        ),
        "invalid_sog_replaced": (
            invalid_sog_replaced
        ),
        "invalid_cog_replaced": (
            invalid_cog_replaced
        ),
        "invalid_heading_replaced": (
            invalid_heading_replaced
        ),
    }

    return result, report


def clean_multi_vessel_dataset(
    input_dir: str | Path,
    output_dir: str | Path,
    temp_dir: str | Path | None = None,
    bucket_count: int = 32,
) -> dict:
    """
    Clean a large multi-file AIS Parquet dataset without loading
    the complete dataset into memory.

    Strategy
    --------
    1. Read each input Parquet part separately.
    2. Route every row to a deterministic MMSI bucket:
           bucket = MMSI % bucket_count
    3. Therefore, all records belonging to the same MMSI are
       guaranteed to end up in the same bucket, even when they
       originally appeared in different Parquet parts.
    4. Load and clean one bucket at a time.
    5. Remove exact duplicates across original Parquet boundaries.
    6. Sort each vessel by MMSI and timestamp.
    7. Save cleaned buckets as a multi-file Parquet dataset.
    8. Validate final row counts and Parquet schema consistency.

    Parameters
    ----------
    input_dir:
        Directory containing candidate part-*.parquet files.

    output_dir:
        Directory for cleaned Parquet files.

    temp_dir:
        Temporary bucket directory.
        If None, a sibling temporary directory is created.

    bucket_count:
        Number of deterministic MMSI buckets.
        Default is 32.

    Returns
    -------
    dict
        Dataset-level cleaning statistics.
    """

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if temp_dir is None:
        temp_dir = (
            output_dir.parent
            / f"{output_dir.name}_tmp_buckets"
        )
    else:
        temp_dir = Path(temp_dir)

    # --------------------------------------------------
    # 1. Validate configuration
    # --------------------------------------------------

    if bucket_count <= 0:
        raise ValueError(
            "bucket_count must be greater than 0."
        )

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
            "No part-*.parquet files found in "
            f"{input_dir}"
        )

    if output_dir.resolve() == temp_dir.resolve():
        raise ValueError(
            "output_dir and temp_dir must be different."
        )

    if output_dir.exists() and any(
        output_dir.iterdir()
    ):
        raise FileExistsError(
            "Output directory is not empty: "
            f"{output_dir}"
        )

    if temp_dir.exists() and any(
        temp_dir.iterdir()
    ):
        raise FileExistsError(
            "Temporary directory is not empty: "
            f"{temp_dir}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "=== MULTI-VESSEL AIS CLEANING ==="
    )
    print(
        f"Input files  = {len(input_files):,}"
    )
    print(
        f"Buckets      = {bucket_count:,}"
    )
    print(
        f"Input dir    = {input_dir}"
    )
    print(
        f"Output dir   = {output_dir}"
    )
    print(
        f"Temp dir     = {temp_dir}"
    )
    print()

    # --------------------------------------------------
    # 2. Route input rows into MMSI buckets
    # --------------------------------------------------

    total_input_rows = 0
    routing_missing_mmsi_rows = 0

    input_mmsi = set()

    print(
        "=== STAGE 1: MMSI BUCKETING ==="
    )

    for file_number, input_file in enumerate(
        input_files,
        start=1,
    ):
        df = pd.read_parquet(
            input_file,
        )

        missing_columns = (
            REQUIRED_CLEANING_COLUMNS
            - set(df.columns)
        )

        if missing_columns:
            raise ValueError(
                f"{input_file.name} is missing "
                f"required columns: "
                f"{sorted(missing_columns)}"
            )

        file_rows = len(df)
        total_input_rows += file_rows

        # Normalize MMSI before bucket assignment.
        df["mmsi"] = pd.to_numeric(
            df["mmsi"],
            errors="coerce",
        ).astype("Int64")

        missing_mmsi_mask = (
            df["mmsi"].isna()
        )

        missing_mmsi_count = int(
            missing_mmsi_mask.sum()
        )

        routing_missing_mmsi_rows += (
            missing_mmsi_count
        )

        # MMSI is required to route records.
        # Missing MMSI rows are accounted for as removed rows.
        routable = df.loc[
            ~missing_mmsi_mask
        ].copy()

        input_mmsi.update(
            routable["mmsi"]
            .astype("int64")
            .unique()
            .tolist()
        )

        if routable.empty:
            print(
                f"Input {file_number:02d}/"
                f"{len(input_files):02d} | "
                f"{input_file.name} | "
                f"rows = {file_rows:,} | "
                f"routable = 0"
            )
            continue

        routable["_bucket"] = (
            routable["mmsi"]
            .astype("int64")
            .mod(bucket_count)
            .astype("int16")
        )

        # Same MMSI always has the same modulo result,
        # therefore one vessel can never be split across buckets.
        for bucket_id, bucket_df in routable.groupby(
            "_bucket",
            sort=True,
        ):
            bucket_id = int(bucket_id)

            bucket_path = (
                temp_dir
                / f"bucket-{bucket_id:02d}"
            )

            bucket_path.mkdir(
                parents=True,
                exist_ok=True,
            )

            bucket_df = (
                bucket_df
                .drop(columns=["_bucket"])
                .reset_index(drop=True)
            )

            temp_file = (
                bucket_path
                / f"{input_file.stem}.parquet"
            )

            bucket_df.to_parquet(
                temp_file,
                index=False,
                engine="pyarrow",
                compression="snappy",
            )

        print(
            f"Input {file_number:02d}/"
            f"{len(input_files):02d} | "
            f"{input_file.name} | "
            f"rows = {file_rows:,} | "
            f"missing MMSI = "
            f"{missing_mmsi_count:,}"
        )

        # Release memory before the next source part.
        del df
        del routable

    print()
    print(
        "=== BUCKETING COMPLETE ==="
    )
    print(
        f"Input rows             = "
        f"{total_input_rows:,}"
    )
    print(
        f"Input MMSI             = "
        f"{len(input_mmsi):,}"
    )
    print(
        f"Missing MMSI at routing = "
        f"{routing_missing_mmsi_rows:,}"
    )
    print()

    # --------------------------------------------------
    # 3. Clean one complete bucket at a time
    # --------------------------------------------------

    print(
        "=== STAGE 2: BUCKET CLEANING ==="
    )

    total_cleaned_rows = 0

    exact_duplicates_removed = 0
    missing_key_rows_removed = (
        routing_missing_mmsi_rows
    )
    invalid_coordinate_rows_removed = 0

    invalid_sog_replaced = 0
    invalid_cog_replaced = 0
    invalid_heading_replaced = 0

    output_mmsi = set()

    output_file_count = 0

    for bucket_id in range(
        bucket_count
    ):
        bucket_path = (
            temp_dir
            / f"bucket-{bucket_id:02d}"
        )

        if not bucket_path.exists():
            continue

        bucket_files = sorted(
            bucket_path.glob("*.parquet")
        )

        if not bucket_files:
            continue

        # Each bucket contains all available records for its MMSI.
        bucket_df = pd.concat(
            (
                pd.read_parquet(file)
                for file in bucket_files
            ),
            ignore_index=True,
        )

        bucket_input_rows = len(
            bucket_df
        )

        cleaned_df, report = (
            clean_ais_data(
                bucket_df
            )
        )

        # Aggregate cleaning statistics.
        exact_duplicates_removed += int(
            report[
                "exact_duplicates_removed"
            ]
        )

        missing_key_rows_removed += int(
            report[
                "missing_key_rows_removed"
            ]
        )

        invalid_coordinate_rows_removed += int(
            report[
                "invalid_coordinate_rows_removed"
            ]
        )

        invalid_sog_replaced += int(
            report[
                "invalid_sog_replaced"
            ]
        )

        invalid_cog_replaced += int(
            report[
                "invalid_cog_replaced"
            ]
        )

        invalid_heading_replaced += int(
            report[
                "invalid_heading_replaced"
            ]
        )

        if cleaned_df.empty:
            print(
                f"Bucket {bucket_id:02d} | "
                f"input = {bucket_input_rows:,} | "
                f"cleaned = 0 | "
                f"output skipped"
            )

            del bucket_df
            del cleaned_df

            continue

        output_mmsi.update(
            cleaned_df["mmsi"]
            .dropna()
            .astype("int64")
            .unique()
            .tolist()
        )

        output_path = (
            output_dir
            / f"part-{output_file_count:05d}.parquet"
        )

        cleaned_df.to_parquet(
            output_path,
            index=False,
            engine="pyarrow",
            compression="snappy",
        )

        total_cleaned_rows += len(
            cleaned_df
        )

        print(
            f"Bucket {bucket_id:02d} | "
            f"input = {bucket_input_rows:,} | "
            f"cleaned = {len(cleaned_df):,} | "
            f"removed = "
            f"{report['rows_removed']:,} | "
            f"file = {output_path.name}"
        )

        output_file_count += 1

        # Release current bucket before reading the next.
        del bucket_df
        del cleaned_df

    # --------------------------------------------------
    # 4. Dataset-level accounting
    # --------------------------------------------------

    total_rows_removed = (
        total_input_rows
        - total_cleaned_rows
    )

    accounted_removed_rows = (
        exact_duplicates_removed
        + missing_key_rows_removed
        + invalid_coordinate_rows_removed
    )

    accounting_consistent = (
        total_rows_removed
        == accounted_removed_rows
    )

    removed_mmsi = (
        input_mmsi - output_mmsi
    )

    # --------------------------------------------------
    # 5. Validate final Parquet dataset
    # --------------------------------------------------

    output_files = sorted(
        output_dir.glob(
            "part-*.parquet"
        )
    )

    if not output_files:
        raise RuntimeError(
            "Cleaning completed but no output "
            "Parquet files were created."
        )

    parquet_files = [
        pq.ParquetFile(file)
        for file in output_files
    ]

    output_metadata_rows = sum(
        parquet_file.metadata.num_rows
        for parquet_file in parquet_files
    )

    output_schemas = [
        parquet_file.schema_arrow
        for parquet_file in parquet_files
    ]

    schema_consistent = all(
        schema == output_schemas[0]
        for schema in output_schemas
    )

    metadata_row_count_consistent = (
        output_metadata_rows
        == total_cleaned_rows
    )

    if not schema_consistent:
        raise RuntimeError(
            "Cleaned Parquet files have "
            "inconsistent schemas."
        )

    if not metadata_row_count_consistent:
        raise RuntimeError(
            "Cleaned row count does not match "
            "Parquet metadata row count."
        )

    if not accounting_consistent:
        raise RuntimeError(
            "Cleaning row accounting is inconsistent. "
            f"Rows removed = {total_rows_removed:,}, "
            f"accounted = {accounted_removed_rows:,}."
        )

    # --------------------------------------------------
    # 6. Save cleaning summary
    # --------------------------------------------------

    summary = {
        "input_files": len(input_files),
        "output_files": len(output_files),
        "bucket_count": bucket_count,
        "original_rows": total_input_rows,
        "cleaned_rows": total_cleaned_rows,
        "rows_removed": total_rows_removed,
        "retention_rate": (
            total_cleaned_rows
            / total_input_rows
            if total_input_rows
            else 0.0
        ),
        "input_mmsi": len(input_mmsi),
        "output_mmsi": len(output_mmsi),
        "mmsi_removed": len(removed_mmsi),
        "mmsi_removed_sample": sorted(
            int(mmsi)
            for mmsi in removed_mmsi
        )[:20],
        "exact_duplicates_removed": (
            exact_duplicates_removed
        ),
        "missing_key_rows_removed": (
            missing_key_rows_removed
        ),
        "invalid_coordinate_rows_removed": (
            invalid_coordinate_rows_removed
        ),
        "invalid_sog_replaced": (
            invalid_sog_replaced
        ),
        "invalid_cog_replaced": (
            invalid_cog_replaced
        ),
        "invalid_heading_replaced": (
            invalid_heading_replaced
        ),
        "schema_consistent": (
            schema_consistent
        ),
        "metadata_row_count_consistent": (
            metadata_row_count_consistent
        ),
        "row_accounting_consistent": (
            accounting_consistent
        ),
    }

    summary_path = (
        output_dir
        / "cleaning_summary.json"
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
    # 7. Remove temporary bucket dataset
    # --------------------------------------------------

    shutil.rmtree(
        temp_dir
    )

    # --------------------------------------------------
    # 8. Final report
    # --------------------------------------------------

    print()
    print(
        "=== MULTI-VESSEL CLEANING COMPLETE ==="
    )
    print(
        f"Original rows               = "
        f"{total_input_rows:,}"
    )
    print(
        f"Cleaned rows                = "
        f"{total_cleaned_rows:,}"
    )
    print(
        f"Rows removed                = "
        f"{total_rows_removed:,}"
    )
    print(
        f"Retention rate              = "
        f"{summary['retention_rate']:.4%}"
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
        f"MMSI removed                = "
        f"{len(removed_mmsi):,}"
    )
    print(
        f"Exact duplicates removed    = "
        f"{exact_duplicates_removed:,}"
    )
    print(
        f"Missing key rows removed    = "
        f"{missing_key_rows_removed:,}"
    )
    print(
        f"Invalid coordinates removed = "
        f"{invalid_coordinate_rows_removed:,}"
    )
    print(
        f"Invalid SOG -> NaN          = "
        f"{invalid_sog_replaced:,}"
    )
    print(
        f"Invalid COG -> NaN          = "
        f"{invalid_cog_replaced:,}"
    )
    print(
        f"Invalid Heading -> NaN      = "
        f"{invalid_heading_replaced:,}"
    )
    print(
        f"Output Parquet files        = "
        f"{len(output_files):,}"
    )
    print(
        f"Schema consistent           = "
        f"{schema_consistent}"
    )
    print(
        f"Row accounting consistent   = "
        f"{accounting_consistent}"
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