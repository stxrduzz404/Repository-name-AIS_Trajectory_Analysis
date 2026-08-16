import numpy as np
import pandas as pd


EARTH_RADIUS_KM = 6371.0088

REQUIRED_TRAJECTORY_COLUMNS = {
    "timestamp",
    "mmsi",
    "lat",
    "lon",
}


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
    # 2. Sort each vessel trajectory
    # --------------------------------------------------

    result = result.sort_values(
        by=["mmsi", "timestamp"]
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 3. Previous point within each vessel
    # --------------------------------------------------

    grouped = result.groupby(
        "mmsi",
        sort=False,
    )

    previous_lat = grouped["lat"].shift(1)
    previous_lon = grouped["lon"].shift(1)

    # --------------------------------------------------
    # 4. Haversine segment distance
    # --------------------------------------------------

    lat1 = np.deg2rad(previous_lat)
    lon1 = np.deg2rad(previous_lon)

    lat2 = np.deg2rad(result["lat"])
    lon2 = np.deg2rad(result["lon"])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    # Numerical safety
    a = np.clip(a, 0.0, 1.0)

    c = 2 * np.arctan2(
        np.sqrt(a),
        np.sqrt(1 - a),
    )

    result["segment_distance_km"] = (
        EARTH_RADIUS_KM * c
    )

    # --------------------------------------------------
    # 5. Time gap within each vessel
    # --------------------------------------------------

    result["time_gap_s"] = (
        grouped["timestamp"]
        .diff()
        .dt.total_seconds()
    )

    # --------------------------------------------------
    # 6. First point of every vessel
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
    # 7. Implied speed
    # --------------------------------------------------

    result["implied_speed_kmh"] = np.where(
        result["time_gap_s"] > 0,
        result["segment_distance_km"]
        / (result["time_gap_s"] / 3600),
        np.nan,
    )

    result["implied_speed_knots"] = (
        result["implied_speed_kmh"] / 1.852
    )

    return result