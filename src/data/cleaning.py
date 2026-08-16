import numpy as np
import pandas as pd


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
    # 2. Remove exact duplicate rows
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
    # 3. Convert invalid navigation values to NaN
    # --------------------------------------------------

    invalid_sog_mask = (
        result["sog"].notna()
        & (
            (result["sog"] < 0)
            | (result["sog"] >= 102.3)
        )
    )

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

    # Heading 511 means unavailable in AIS.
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
    # 4. Remove unusable trajectory rows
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
    # 5. Remove invalid coordinates
    # --------------------------------------------------

    invalid_coordinate_mask = (
        ~result["lat"].between(-90, 90)
        | ~result["lon"].between(-180, 180)
    )

    invalid_coordinate_rows_removed = int(
        invalid_coordinate_mask.sum()
    )

    result = result.loc[
        ~invalid_coordinate_mask
    ].copy()

    # --------------------------------------------------
    # 6. Sort cleaned trajectories
    # --------------------------------------------------

    result = (
        result
        .sort_values(
            by=["mmsi", "timestamp"]
        )
        .reset_index(drop=True)
    )

    # --------------------------------------------------
    # 7. Cleaning report
    # --------------------------------------------------

    report = {
        "original_rows": original_rows,
        "cleaned_rows": len(result),
        "rows_removed": original_rows - len(result),
        "exact_duplicates_removed": exact_duplicates_removed,
        "missing_key_rows_removed": missing_key_rows_removed,
        "invalid_coordinate_rows_removed": (
            invalid_coordinate_rows_removed
        ),
        "invalid_sog_replaced": invalid_sog_replaced,
        "invalid_cog_replaced": invalid_cog_replaced,
        "invalid_heading_replaced": (
            invalid_heading_replaced
        ),
    }

    return result, report