from pathlib import Path

import matplotlib.pyplot as plt

from src.data.noaa_loader import load_noaa_vessel
from src.data.validation import validate_ais_data
from src.features.trajectory import add_trajectory_features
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

TARGET_MMSI = 572912210


# --------------------------------------------------
# 1. Load and standardize NOAA AIS data
# --------------------------------------------------

print("=== NOAA AIS Smoke Test 2 ===")
print()
print(f"Input file: {INPUT_FILE}")

df = load_noaa_vessel(
    INPUT_FILE,
    mmsi=TARGET_MMSI,
)

print(f"Rows loaded: {len(df)}")


# --------------------------------------------------
# 2. Sort trajectory
# --------------------------------------------------

df = df.sort_values(
    by=["mmsi", "timestamp"]
).reset_index(drop=True)


# --------------------------------------------------
# 3. Check timestamp result
# --------------------------------------------------

print()
print("Invalid timestamps:", df["timestamp"].isna().sum())

print()
print("First 5 timestamps:")
print(df["timestamp"].head())

print()
print("Last 5 timestamps:")
print(df["timestamp"].tail())

print()
print(
    "Timestamp sorted:",
    df["timestamp"].is_monotonic_increasing,
)


# --------------------------------------------------
# 4. Data quality validation
# --------------------------------------------------

print()
print("=== Data Quality Validation ===")

validation_report = validate_ais_data(df)

print()
print("Missing values:")
for column, count in validation_report["missing_values"].items():
    print(f"{column}: {count}")

print()
print("Invalid LAT:", validation_report["invalid_lat"])
print("Invalid LON:", validation_report["invalid_lon"])

print()
print(
    "Exact duplicate rows:",
    validation_report["exact_duplicates"],
)

print(
    "Duplicate timestamps:",
    validation_report["duplicate_timestamps"],
)

print()
print(
    "Invalid / unavailable SOG:",
    validation_report["invalid_sog"],
)

print(
    "Invalid / unavailable COG:",
    validation_report["invalid_cog"],
)

print()
print(
    "SOG range:",
    df["sog"].min(),
    "to",
    df["sog"].max(),
)

print(
    "COG range:",
    df["cog"].min(),
    "to",
    df["cog"].max(),
)


# --------------------------------------------------
# 6. Confirm project standard schema
# --------------------------------------------------

print()
print("=== Project Standard Schema ===")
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
# 9. Add trajectory features
# --------------------------------------------------

print()
print("=== Trajectory Feature Calculation ===")

df = add_trajectory_features(df)


# Basic trajectory statistics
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
# 10. Check trajectory speed
# --------------------------------------------------

print()
print("=== Trajectory Speed Check ===")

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