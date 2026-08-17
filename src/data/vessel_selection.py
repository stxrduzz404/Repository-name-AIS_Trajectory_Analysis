import pandas as pd


REQUIRED_INVENTORY_COLUMNS = {
    "mmsi",
    "point_count",
    "valid_position_ratio",
    "transceiver_class",
}


def select_candidate_vessels(
    inventory: pd.DataFrame,
    class_a_min_points: int = 300,
    class_b_min_points: int = 100,
    min_valid_position_ratio: float = 0.99,
) -> tuple[pd.DataFrame, dict]:
    """
    Select candidate vessels for trajectory analysis.

    Selection Criteria v1:
    - Class A: at least 300 AIS points
    - Class B: at least 100 AIS points
    - Valid position ratio >= 0.99
    - MIXED / UNKNOWN transceiver classes are excluded

    Thresholds are configurable so future experiments can
    evaluate alternative selection criteria.

    Parameters
    ----------
    inventory:
        Vessel inventory DataFrame.

    class_a_min_points:
        Minimum number of AIS points for Class A vessels.

    class_b_min_points:
        Minimum number of AIS points for Class B vessels.

    min_valid_position_ratio:
        Minimum acceptable ratio of valid geographic positions.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        Selected candidate vessels and selection report.
    """

    # --------------------------------------------------
    # 1. Check required columns
    # --------------------------------------------------

    missing_columns = (
        REQUIRED_INVENTORY_COLUMNS
        - set(inventory.columns)
    )

    if missing_columns:
        raise ValueError(
            "Vessel inventory is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    data = inventory.copy()

    # --------------------------------------------------
    # 2. Build selection masks
    # --------------------------------------------------

    valid_position_mask = (
        data["valid_position_ratio"]
        >= min_valid_position_ratio
    )

    class_a_mask = (
        (data["transceiver_class"] == "A")
        & (data["point_count"] >= class_a_min_points)
        & valid_position_mask
    )

    class_b_mask = (
        (data["transceiver_class"] == "B")
        & (data["point_count"] >= class_b_min_points)
        & valid_position_mask
    )

    selected_mask = (
        class_a_mask
        | class_b_mask
    )

    # --------------------------------------------------
    # 3. Select candidate vessels
    # --------------------------------------------------

    selected = (
        data.loc[selected_mask]
        .copy()
        .reset_index(drop=True)
    )

    # --------------------------------------------------
    # 4. Selection report
    # --------------------------------------------------

    raw_mmsi = len(data)

    selected_a = int(
        class_a_mask.sum()
    )

    selected_b = int(
        class_b_mask.sum()
    )

    selected_total = len(selected)

    report = {
        "raw_mmsi": raw_mmsi,
        "selected_class_a": selected_a,
        "selected_class_b": selected_b,
        "selected_total": selected_total,
        "retention_rate": (
            selected_total / raw_mmsi
            if raw_mmsi > 0
            else 0.0
        ),
        "excluded_mixed": int(
            (
                data["transceiver_class"]
                == "MIXED"
            ).sum()
        ),
        "excluded_unknown": int(
            (
                data["transceiver_class"]
                == "UNKNOWN"
            ).sum()
        ),
        "class_a_min_points": (
            class_a_min_points
        ),
        "class_b_min_points": (
            class_b_min_points
        ),
        "min_valid_position_ratio": (
            min_valid_position_ratio
        ),
    }

    return selected, report
def build_research_vessel_selection_v1(
    quality_statistics_path,
    review_output_path,
    selected_output_path,
    excluded_output_path,
):
    """
    Build research vessel selection v1 from per-vessel
    trajectory quality statistics.

    Hard-fail rules
    ---------------
    1. Invalid ship MMSI:
       - 9-digit ship-station MMSI
       - MID must be in 201-775

    2. Severe persistent speed anomaly:
       - p99 implied speed > 50 knots
       OR
       - more than 1% of valid implied-speed segments > 50 knots

    Review-only rules
    -----------------
    Speed review:
       - p99 implied speed > 30 knots
       OR
       - more than 1% of segments > 30 knots

    Time review:
       Class A:
       - p95 time gap > 600 s
       OR gap > 600 s ratio > 5%

       Class B:
       - p95 time gap > 1800 s
       OR gap > 600 s ratio > 30%
    """

    from pathlib import Path
    import pandas as pd

    quality_statistics_path = Path(
        quality_statistics_path
    )
    review_output_path = Path(
        review_output_path
    )
    selected_output_path = Path(
        selected_output_path
    )
    excluded_output_path = Path(
        excluded_output_path
    )

    if not quality_statistics_path.exists():
        raise FileNotFoundError(
            f"Quality statistics not found: "
            f"{quality_statistics_path}"
        )

    df = pd.read_csv(
        quality_statistics_path
    )

    required_columns = {
        "mmsi",
        "transceiver_class",
        "point_count",
        "p95_time_gap_s",
        "gap_gt_600s_ratio",
        "p99_implied_speed_knots",
        "implied_speed_gt_30kn_ratio",
        "implied_speed_gt_50kn_ratio",
    }

    missing_columns = (
        required_columns
        - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing quality-statistics columns: "
            f"{sorted(missing_columns)}"
        )

    # --------------------------------------------------
    # 1. Ship MMSI identity quality
    # --------------------------------------------------

    mmsi_string = (
        df["mmsi"]
        .astype("int64")
        .astype(str)
        .str.zfill(9)
    )

    mid = pd.to_numeric(
        mmsi_string.str[:3],
        errors="coerce",
    )

    df["invalid_ship_mmsi_flag"] = ~(
        mmsi_string.str.len().eq(9)
        & mid.between(
            201,
            775,
            inclusive="both",
        )
    )

    # --------------------------------------------------
    # 2. Speed quality
    # --------------------------------------------------

    df["speed_review_flag"] = (
        (
            df[
                "p99_implied_speed_knots"
            ]
            > 30
        )
        |
        (
            df[
                "implied_speed_gt_30kn_ratio"
            ]
            > 0.01
        )
    )

    df["severe_speed_flag"] = (
        (
            df[
                "p99_implied_speed_knots"
            ]
            > 50
        )
        |
        (
            df[
                "implied_speed_gt_50kn_ratio"
            ]
            > 0.01
        )
    )

    # --------------------------------------------------
    # 3. Time-gap quality
    # --------------------------------------------------

    class_a = (
        df["transceiver_class"]
        .eq("A")
    )

    class_b = (
        df["transceiver_class"]
        .eq("B")
    )

    df["time_review_flag"] = (
        (
            class_a
            & (
                (
                    df["p95_time_gap_s"]
                    > 600
                )
                |
                (
                    df[
                        "gap_gt_600s_ratio"
                    ]
                    > 0.05
                )
            )
        )
        |
        (
            class_b
            & (
                (
                    df["p95_time_gap_s"]
                    > 1800
                )
                |
                (
                    df[
                        "gap_gt_600s_ratio"
                    ]
                    > 0.30
                )
            )
        )
    )

    # --------------------------------------------------
    # 4. Filtering v1 decision
    # --------------------------------------------------

    df["hard_fail_v1"] = (
        df["invalid_ship_mmsi_flag"]
        | df["severe_speed_flag"]
    )

    df["manual_review_flag"] = (
        df["speed_review_flag"]
        | df["time_review_flag"]
    )

    df["research_keep_v1"] = (
        ~df["hard_fail_v1"]
    )

    selected = (
        df.loc[
            df["research_keep_v1"]
        ]
        .copy()
    )

    excluded = (
        df.loc[
            ~df["research_keep_v1"]
        ]
        .copy()
    )

    # --------------------------------------------------
    # 5. Integrity checks
    # --------------------------------------------------

    if (
        len(selected)
        + len(excluded)
        != len(df)
    ):
        raise RuntimeError(
            "Vessel accounting failed."
        )

    input_points = int(
        df["point_count"].sum()
    )

    selected_points = int(
        selected["point_count"].sum()
    )

    excluded_points = int(
        excluded["point_count"].sum()
    )

    if (
        selected_points
        + excluded_points
        != input_points
    ):
        raise RuntimeError(
            "Point accounting failed."
        )

    # --------------------------------------------------
    # 6. Save outputs
    # --------------------------------------------------

    for path in [
        review_output_path,
        selected_output_path,
        excluded_output_path,
    ]:
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    df.to_csv(
        review_output_path,
        index=False,
    )

    selected.to_csv(
        selected_output_path,
        index=False,
    )

    excluded.to_csv(
        excluded_output_path,
        index=False,
    )

    # --------------------------------------------------
    # 7. Report
    # --------------------------------------------------

    print(
        "=== RESEARCH VESSEL "
        "SELECTION V1 COMPLETE ==="
    )

    print(
        f"Input vessels          = "
        f"{len(df):,}"
    )

    print(
        f"Invalid ship MMSI      = "
        f"{int(df['invalid_ship_mmsi_flag'].sum()):,}"
    )

    print(
        f"Speed review           = "
        f"{int(df['speed_review_flag'].sum()):,}"
    )

    print(
        f"Severe speed           = "
        f"{int(df['severe_speed_flag'].sum()):,}"
    )

    print(
        f"Time review            = "
        f"{int(df['time_review_flag'].sum()):,}"
    )

    print(
        f"Hard fail              = "
        f"{int(df['hard_fail_v1'].sum()):,}"
    )

    print(
        f"Selected vessels       = "
        f"{len(selected):,}"
    )

    print(
        f"Excluded vessels       = "
        f"{len(excluded):,}"
    )

    print(
        f"Selected Class A       = "
        f"{int(selected['transceiver_class'].eq('A').sum()):,}"
    )

    print(
        f"Selected Class B       = "
        f"{int(selected['transceiver_class'].eq('B').sum()):,}"
    )

    print(
        f"Selected points        = "
        f"{selected_points:,}"
    )

    print(
        f"Excluded points        = "
        f"{excluded_points:,}"
    )

    print(
        f"Point accounting       = "
        f"{input_points:,}"
    )

    print(
        f"Retention rate         = "
        f"{len(selected) / len(df):.4%}"
    )

    return {
        "input_vessels": len(df),
        "selected_vessels": len(selected),
        "excluded_vessels": len(excluded),
        "selected_points": selected_points,
        "excluded_points": excluded_points,
    }


def build_research_trajectory_dataset_v1(
    trajectory_input_dir,
    selected_vessels_path,
    output_dir,
):
    """
    Filter the complete trajectory-feature dataset using
    Research Vessel Selection v1.

    The original trajectory-feature dataset is never modified.
    """

    from pathlib import Path
    import pandas as pd
    import pyarrow.parquet as pq

    trajectory_input_dir = Path(
        trajectory_input_dir
    )

    selected_vessels_path = Path(
        selected_vessels_path
    )

    output_dir = Path(
        output_dir
    )

    if not trajectory_input_dir.exists():
        raise FileNotFoundError(
            f"Trajectory input directory not found: "
            f"{trajectory_input_dir}"
        )

    if not selected_vessels_path.exists():
        raise FileNotFoundError(
            f"Selected vessel file not found: "
            f"{selected_vessels_path}"
        )

    input_files = sorted(
        trajectory_input_dir.glob(
            "part-*.parquet"
        )
    )

    if not input_files:
        raise FileNotFoundError(
            "No trajectory part-*.parquet "
            "files found."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    existing_files = list(
        output_dir.glob(
            "part-*.parquet"
        )
    )

    if existing_files:
        raise FileExistsError(
            f"Output already contains "
            f"{len(existing_files)} Parquet files."
        )

    selected_vessels = pd.read_csv(
        selected_vessels_path,
        usecols=["mmsi"],
    )

    selected_mmsi = set(
        pd.to_numeric(
            selected_vessels["mmsi"],
            errors="coerce",
        )
        .dropna()
        .astype("int64")
        .tolist()
    )

    total_input_rows = 0
    total_output_rows = 0

    input_mmsi = set()
    output_mmsi = set()

    print(
        "=== RESEARCH TRAJECTORY "
        "DATASET V1 ==="
    )

    print(
        f"Selected MMSI = "
        f"{len(selected_mmsi):,}"
    )

    print()

    for number, input_file in enumerate(
        input_files,
        start=1,
    ):
        df = pd.read_parquet(
            input_file
        )

        total_input_rows += len(df)

        part_input_mmsi = set(
            df["mmsi"]
            .dropna()
            .astype("int64")
            .unique()
            .tolist()
        )

        input_mmsi.update(
            part_input_mmsi
        )

        kept = (
            df.loc[
                df["mmsi"]
                .astype("int64")
                .isin(selected_mmsi)
            ]
            .copy()
        )

        output_mmsi.update(
            kept["mmsi"]
            .dropna()
            .astype("int64")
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

        total_output_rows += len(
            kept
        )

        print(
            f"Part {number:02d}/"
            f"{len(input_files):02d} | "
            f"input = {len(df):,} | "
            f"kept = {len(kept):,}"
        )

        del df
        del kept

    # --------------------------------------------------
    # Integrity checks
    # --------------------------------------------------

    if output_mmsi != selected_mmsi:
        missing = (
            selected_mmsi
            - output_mmsi
        )

        raise RuntimeError(
            "Selected MMSI missing from output. "
            f"Missing count: {len(missing)}"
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
        parquet_file.metadata.num_rows
        for parquet_file in parquet_files
    )

    schemas = [
        parquet_file.schema_arrow
        for parquet_file in parquet_files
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
            "Research dataset schema "
            "is inconsistent."
        )

    if not metadata_consistent:
        raise RuntimeError(
            "Research dataset row count "
            "does not match metadata."
        )

    print()

    print(
        "=== RESEARCH TRAJECTORY "
        "DATASET V1 COMPLETE ==="
    )

    print(
        f"Input rows            = "
        f"{total_input_rows:,}"
    )

    print(
        f"Output rows           = "
        f"{total_output_rows:,}"
    )

    print(
        f"Rows excluded         = "
        f"{total_input_rows - total_output_rows:,}"
    )

    print(
        f"Selected MMSI         = "
        f"{len(selected_mmsi):,}"
    )

    print(
        f"Output MMSI           = "
        f"{len(output_mmsi):,}"
    )

    print(
        f"Output Parquet files  = "
        f"{len(output_files):,}"
    )

    print(
        f"Schema consistent     = "
        f"{schema_consistent}"
    )

    print(
        f"Metadata consistent   = "
        f"{metadata_consistent}"
    )

    print(
        f"Output                = "
        f"{output_dir}"
    )

    return {
        "input_rows": total_input_rows,
        "output_rows": total_output_rows,
        "selected_mmsi": len(
            selected_mmsi
        ),
        "output_mmsi": len(
            output_mmsi
        ),
    }