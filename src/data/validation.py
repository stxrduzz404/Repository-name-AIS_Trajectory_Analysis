import pandas as pd


REQUIRED_AIS_COLUMNS = {
    "timestamp",
    "mmsi",
    "lat",
    "lon",
    "sog",
    "cog",
}


def validate_ais_data(df: pd.DataFrame) -> dict:
    """
    Check basic AIS trajectory data quality.

    This function does not modify or remove any rows.
    It only reports potential data quality problems.

    Parameters
    ----------
    df:
        AIS DataFrame using the project standard schema.

    Returns
    -------
    dict
        Data quality statistics.
    """

    # --------------------------------------------------
    # 1. Check required columns
    # --------------------------------------------------

    missing_columns = REQUIRED_AIS_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            "AIS data is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    # --------------------------------------------------
    # 2. Missing values
    # --------------------------------------------------

    key_columns = [
        "mmsi",
        "timestamp",
        "lat",
        "lon",
        "sog",
        "cog",
    ]

    missing_values = (
        df[key_columns]
        .isna()
        .sum()
        .to_dict()
    )

    # --------------------------------------------------
    # 3. Coordinate validity
    # --------------------------------------------------

    invalid_lat = (
        df["lat"].notna()
        & ~df["lat"].between(-90, 90)
    ).sum()

    invalid_lon = (
        df["lon"].notna()
        & ~df["lon"].between(-180, 180)
    ).sum()

    # --------------------------------------------------
    # 4. Duplicate checks
    # --------------------------------------------------

    exact_duplicates = df.duplicated().sum()

    duplicate_timestamps = df.duplicated(
        subset=["mmsi", "timestamp"]
    ).sum()

    # --------------------------------------------------
    # 5. AIS navigation value checks
    # --------------------------------------------------

    invalid_sog = (
        df["sog"].notna()
        & (
            (df["sog"] < 0)
            | (df["sog"] >= 102.3)
        )
    ).sum()

    invalid_cog = (
        df["cog"].notna()
        & (
            (df["cog"] < 0)
            | (df["cog"] >= 360)
        )
    ).sum()

    # --------------------------------------------------
    # 6. Build validation report
    # --------------------------------------------------

    report = {
        "rows": len(df),
        "missing_values": missing_values,
        "invalid_lat": int(invalid_lat),
        "invalid_lon": int(invalid_lon),
        "exact_duplicates": int(exact_duplicates),
        "duplicate_timestamps": int(duplicate_timestamps),
        "invalid_sog": int(invalid_sog),
        "invalid_cog": int(invalid_cog),
    }

    return report