from pathlib import Path

import pandas as pd


REQUIRED_NOAA_COLUMNS = {
    "MMSI",
    "BaseDateTime",
    "LAT",
    "LON",
    "TransceiverClass",
}


def build_noaa_vessel_inventory(
    csv_path: str | Path,
    chunksize: int = 500_000,
) -> pd.DataFrame:
    """
    Build a per-vessel inventory from a NOAA AIS CSV file.

    The input file is processed in chunks so large daily AIS
    files do not need to be loaded into memory all at once.

    Inventory fields:
    - mmsi
    - point_count
    - valid_position_points
    - first_timestamp
    - last_timestamp
    - observation_minutes
    - valid_position_ratio
    - class_a_records
    - class_b_records
    - transceiver_class

    Transceiver class:
    - A: only Class A records
    - B: only Class B records
    - MIXED: both Class A and Class B records
    - UNKNOWN: neither A nor B records

    Parameters
    ----------
    csv_path:
        NOAA AIS CSV file.

    chunksize:
        Number of rows processed at a time.

    Returns
    -------
    pd.DataFrame
        One row per MMSI.
    """

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"NOAA AIS file not found: {csv_path}"
        )

    # --------------------------------------------------
    # 1. Check input columns
    # --------------------------------------------------

    available_columns = pd.read_csv(
        csv_path,
        nrows=0,
    ).columns.tolist()

    missing_columns = (
        REQUIRED_NOAA_COLUMNS
        - set(available_columns)
    )

    if missing_columns:
        raise ValueError(
            "NOAA AIS data is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    chunk_summaries = []

    # --------------------------------------------------
    # 2. Process large CSV in chunks
    # --------------------------------------------------

    for chunk in pd.read_csv(
        csv_path,
        usecols=[
            "MMSI",
            "BaseDateTime",
            "LAT",
            "LON",
            "TransceiverClass",
        ],
        chunksize=chunksize,
    ):

        chunk["MMSI"] = pd.to_numeric(
            chunk["MMSI"],
            errors="coerce",
        )

        chunk["BaseDateTime"] = pd.to_datetime(
            chunk["BaseDateTime"],
            errors="coerce",
            utc=True,
        )

        chunk["LAT"] = pd.to_numeric(
            chunk["LAT"],
            errors="coerce",
        )

        chunk["LON"] = pd.to_numeric(
            chunk["LON"],
            errors="coerce",
        )

        chunk["TransceiverClass"] = (
            chunk["TransceiverClass"]
            .astype("string")
            .str.strip()
            .str.upper()
        )

        # Remove rows without MMSI because they cannot
        # be assigned to a vessel.
        chunk = chunk.dropna(
            subset=["MMSI"]
        ).copy()

        # --------------------------------------------------
        # 3. Basic quality flags
        # --------------------------------------------------

        chunk["valid_position"] = (
            chunk["LAT"].between(-90, 90)
            & chunk["LON"].between(-180, 180)
        )

        chunk["is_class_a"] = (
            chunk["TransceiverClass"] == "A"
        )

        chunk["is_class_b"] = (
            chunk["TransceiverClass"] == "B"
        )

        # --------------------------------------------------
        # 4. Summarize each MMSI inside this chunk
        # --------------------------------------------------

        summary = (
            chunk
            .groupby(
                "MMSI",
                sort=False,
            )
            .agg(
                point_count=(
                    "MMSI",
                    "size",
                ),
                valid_position_points=(
                    "valid_position",
                    "sum",
                ),
                class_a_records=(
                    "is_class_a",
                    "sum",
                ),
                class_b_records=(
                    "is_class_b",
                    "sum",
                ),
                first_timestamp=(
                    "BaseDateTime",
                    "min",
                ),
                last_timestamp=(
                    "BaseDateTime",
                    "max",
                ),
            )
            .reset_index()
        )

        chunk_summaries.append(summary)

    if not chunk_summaries:
        raise ValueError(
            f"No usable MMSI data found in {csv_path.name}"
        )

    # --------------------------------------------------
    # 5. Combine summaries from all chunks
    # --------------------------------------------------

    inventory = pd.concat(
        chunk_summaries,
        ignore_index=True,
    )

    inventory = (
        inventory
        .groupby(
            "MMSI",
            as_index=False,
        )
        .agg(
            point_count=(
                "point_count",
                "sum",
            ),
            valid_position_points=(
                "valid_position_points",
                "sum",
            ),
            class_a_records=(
                "class_a_records",
                "sum",
            ),
            class_b_records=(
                "class_b_records",
                "sum",
            ),
            first_timestamp=(
                "first_timestamp",
                "min",
            ),
            last_timestamp=(
                "last_timestamp",
                "max",
            ),
        )
    )

    # --------------------------------------------------
    # 6. Final inventory features
    # --------------------------------------------------

    inventory = inventory.rename(
        columns={
            "MMSI": "mmsi",
        }
    )

    inventory["mmsi"] = (
        inventory["mmsi"]
        .astype("int64")
    )

    inventory["class_a_records"] = (
        inventory["class_a_records"]
        .astype("int64")
    )

    inventory["class_b_records"] = (
        inventory["class_b_records"]
        .astype("int64")
    )

    inventory["observation_minutes"] = (
        (
            inventory["last_timestamp"]
            - inventory["first_timestamp"]
        )
        .dt.total_seconds()
        / 60
    )

    inventory["valid_position_ratio"] = (
        inventory["valid_position_points"]
        / inventory["point_count"]
    )

    # --------------------------------------------------
    # 7. Determine transceiver class per MMSI
    # --------------------------------------------------

    has_class_a = (
        inventory["class_a_records"] > 0
    )

    has_class_b = (
        inventory["class_b_records"] > 0
    )

    inventory["transceiver_class"] = pd.Series(
        "UNKNOWN",
        index=inventory.index,
        dtype="string",
    )

    inventory.loc[
        has_class_a & ~has_class_b,
        "transceiver_class",
    ] = "A"

    inventory.loc[
        ~has_class_a & has_class_b,
        "transceiver_class",
    ] = "B"

    inventory.loc[
        has_class_a & has_class_b,
        "transceiver_class",
    ] = "MIXED"

    # --------------------------------------------------
    # 8. Sort inventory
    # --------------------------------------------------

    inventory = (
        inventory
        .sort_values(
            "point_count",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    return inventory