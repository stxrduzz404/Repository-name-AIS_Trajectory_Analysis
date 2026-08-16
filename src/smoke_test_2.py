from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "noaa"
    / "2018"
    / "NEPTUNE_572912210_raw.csv"
)


# --------------------------------------------------
# 1. Load extracted AIS data
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("=== NOAA AIS Smoke Test 2 ===")
print()
print(f"Input file: {INPUT_FILE}")
print(f"Rows loaded: {len(df)}")


# --------------------------------------------------
# 2. Convert BaseDateTime to datetime
# --------------------------------------------------

df["BaseDateTime"] = pd.to_datetime(
    df["BaseDateTime"],
    errors="coerce",
    utc=True,
)

print()
print("Invalid timestamps:", df["BaseDateTime"].isna().sum())


# --------------------------------------------------
# 3. Sort by MMSI and timestamp
# --------------------------------------------------

df = df.sort_values(
    by=["MMSI", "BaseDateTime"]
).reset_index(drop=True)


# --------------------------------------------------
# 4. Check result
# --------------------------------------------------

print()
print("First 5 timestamps:")
print(df["BaseDateTime"].head())

print()
print("Last 5 timestamps:")
print(df["BaseDateTime"].tail())

print()
print(
    "Timestamp sorted:",
    df["BaseDateTime"].is_monotonic_increasing,
)
# --------------------------------------------------
# 5. Data quality check
# --------------------------------------------------

print()
print("=== Data Quality Check ===")


# Check missing values in key trajectory columns
key_columns = [
    "MMSI",
    "BaseDateTime",
    "LAT",
    "LON",
    "SOG",
    "COG",
]

print()
print("Missing values:")
print(df[key_columns].isna().sum())


# Check invalid coordinates
invalid_lat = (~df["LAT"].between(-90, 90)).sum()
invalid_lon = (~df["LON"].between(-180, 180)).sum()

print()
print("Invalid LAT:", invalid_lat)
print("Invalid LON:", invalid_lon)


# Check duplicates
exact_duplicates = df.duplicated().sum()

duplicate_timestamps = df.duplicated(
    subset=["MMSI", "BaseDateTime"]
).sum()

print()
print("Exact duplicate rows:", exact_duplicates)
print("Duplicate timestamps:", duplicate_timestamps)
# --------------------------------------------------
# 6. Check AIS navigation values
# --------------------------------------------------

print()
print("=== Navigation Value Check ===")

invalid_sog = (
    (df["SOG"] < 0)
    | (df["SOG"] == 102.3)
).sum()

invalid_cog = (
    (df["COG"] < 0)
    | (df["COG"] >= 360)
).sum()

print("Invalid / unavailable SOG:", invalid_sog)
print("Invalid / unavailable COG:", invalid_cog)

print()
print("SOG range:", df["SOG"].min(), "to", df["SOG"].max())
print("COG range:", df["COG"].min(), "to", df["COG"].max())
# --------------------------------------------------
# 7. Convert NOAA columns to project standard schema
# --------------------------------------------------

print()
print("=== Column Mapping ===")

column_mapping = {
    "BaseDateTime": "timestamp",
    "MMSI": "mmsi",
    "LAT": "lat",
    "LON": "lon",
    "SOG": "sog",
    "COG": "cog",
    "Heading": "heading",
    "VesselName": "vessel_name",
    "IMO": "imo",
    "CallSign": "call_sign",
    "VesselType": "vessel_type",
    "Status": "status",
    "Length": "length",
    "Width": "width",
    "Draft": "draft",
    "Cargo": "cargo",
    "TransceiverClass": "transceiver_class",
}

df = df.rename(columns=column_mapping)

print("Mapped columns:")
print(df.columns.tolist())
# --------------------------------------------------
# 8. Save cleaned and standardized data
# --------------------------------------------------

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "noaa"
    / "2018"
    / "NEPTUNE_572912210_clean.csv"
)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(
    OUTPUT_FILE,
    index=False,
)

print()
print(f"Processed file saved to: {OUTPUT_FILE}")
print(f"Processed rows: {len(df)}")
# --------------------------------------------------
# 9. Calculate trajectory segment distances
# --------------------------------------------------

print()
print("=== Trajectory Distance Calculation ===")

EARTH_RADIUS_KM = 6371.0088

# Previous AIS point
lat1 = np.radians(df["lat"].shift(1))
lon1 = np.radians(df["lon"].shift(1))

# Current AIS point
lat2 = np.radians(df["lat"])
lon2 = np.radians(df["lon"])

# Difference between two consecutive points
dlat = lat2 - lat1
dlon = lon2 - lon1

# Haversine formula
a = (
    np.sin(dlat / 2) ** 2
    + np.cos(lat1)
    * np.cos(lat2)
    * np.sin(dlon / 2) ** 2
)

c = 2 * np.arctan2(
    np.sqrt(a),
    np.sqrt(1 - a),
)

df["segment_distance_km"] = EARTH_RADIUS_KM * c

# The first point has no previous point
df.loc[df.index[0], "segment_distance_km"] = 0.0


# Time difference between consecutive AIS points
df["time_gap_s"] = (
    df["timestamp"]
    .diff()
    .dt.total_seconds()
)

df.loc[df.index[0], "time_gap_s"] = 0.0


# Basic distance statistics
total_distance_km = df["segment_distance_km"].sum()
max_segment_km = df["segment_distance_km"].max()
median_segment_km = df["segment_distance_km"].median()

print(f"Total distance (preliminary): {total_distance_km:.3f} km")
print(f"Maximum segment distance: {max_segment_km:.3f} km")
print(f"Median segment distance: {median_segment_km:.3f} km")

print()
print("First 10 trajectory segments:")
print(
    df[
        [
            "timestamp",
            "lat",
            "lon",
            "sog",
            "time_gap_s",
            "segment_distance_km",
        ]
    ]
    .head(10)
    .to_string(index=False)
)
# --------------------------------------------------
# 10. Check trajectory for unrealistic jumps
# --------------------------------------------------

print()
print("=== Trajectory Speed Check ===")

# Convert segment distance / time into km/h
df["implied_speed_kmh"] = np.where(
    df["time_gap_s"] > 0,
    df["segment_distance_km"] / (df["time_gap_s"] / 3600),
    np.nan,
)

# Convert km/h to knots
df["implied_speed_knots"] = (
    df["implied_speed_kmh"] / 1.852
)

print(
    "Maximum time gap:",
    df["time_gap_s"].max(),
    "seconds",
)

print(
    "Maximum implied speed:",
    round(df["implied_speed_knots"].max(), 2),
    "knots",
)

print()
print("Top 10 fastest trajectory segments:")

print(
    df[
        [
            "timestamp",
            "lat",
            "lon",
            "sog",
            "time_gap_s",
            "segment_distance_km",
            "implied_speed_knots",
        ]
    ]
    .sort_values(
        "implied_speed_knots",
        ascending=False,
    )
    .head(10)
    .to_string(index=False)
)
# --------------------------------------------------
# 11. Save reconstructed trajectory
# --------------------------------------------------

TRAJECTORY_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "noaa"
    / "2018"
    / "NEPTUNE_572912210_trajectory.csv"
)

df.to_csv(
    TRAJECTORY_FILE,
    index=False,
)

print()
print("=== Trajectory Saved ===")
print(f"File: {TRAJECTORY_FILE}")
print(f"Trajectory points: {len(df)}")
print(f"Raw cumulative distance: {total_distance_km:.3f} km")
# --------------------------------------------------
# 12. Plot reconstructed trajectory
# --------------------------------------------------

print()
print("=== Plotting Trajectory ===")

FIGURE_FILE = (
    PROJECT_ROOT
    / "reports"
    / "figures"
    / "noaa"
    / "2018"
    / "NEPTUNE_572912210_trajectory.png"
)

FIGURE_FILE.parent.mkdir(
    parents=True,
    exist_ok=True,
)

fig, ax = plt.subplots(
    figsize=(10, 7)
)

# Draw trajectory
ax.plot(
    df["lon"],
    df["lat"],
    linewidth=1.5,
    label="Trajectory",
)

# Start point
ax.scatter(
    df.iloc[0]["lon"],
    df.iloc[0]["lat"],
    s=80,
    marker="o",
    label="Start",
    zorder=3,
)

# End point
ax.scatter(
    df.iloc[-1]["lon"],
    df.iloc[-1]["lat"],
    s=80,
    marker="X",
    label="End",
    zorder=3,
)

ax.set_title(
    "NEPTUNE (MMSI 572912210)\n"
    "AIS Trajectory - 2018-01-01"
)

ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")

ax.grid(True)
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURE_FILE,
    dpi=200,
)

plt.close(fig)

print(f"Trajectory figure saved to:")
print(FIGURE_FILE)
print()
print("=== NOAA AIS SMOKE TEST 2 PASSED ===")
print(f"Vessel: NEPTUNE")
print(f"MMSI: 572912210")
print(f"Trajectory points: {len(df)}")
print(f"Raw cumulative distance: {total_distance_km:.3f} km")
print(
    f"Maximum implied speed: "
    f"{df['implied_speed_knots'].max():.2f} knots"
)