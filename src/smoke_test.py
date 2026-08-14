from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# 1. 找到專案路徑
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "sample_ais.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "interim" / "sample_ais_cleaned.csv"
FIGURE_FILE = PROJECT_ROOT / "reports" / "figures" / "ais_smoke_test.png"


# ============================================================
# 2. 建立輸出資料夾
# ============================================================

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
FIGURE_FILE.parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. 讀取 AIS CSV
# ============================================================

print("=== AIS SMOKE TEST START ===")
print(f"Reading: {RAW_FILE}")

df = pd.read_csv(RAW_FILE)

print(f"Rows loaded: {len(df)}")


# ============================================================
# 4. 檢查必要欄位
# ============================================================

required_columns = {
    "timestamp",
    "mmsi",
    "lat",
    "lon",
    "sog",
    "cog",
}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# 5. 基本資料整理
# ============================================================

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

numeric_columns = [
    "mmsi",
    "lat",
    "lon",
    "sog",
    "cog",
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

df = df.dropna(
    subset=["timestamp", "mmsi", "lat", "lon"]
)

# 合法經緯度範圍
df = df[
    df["lat"].between(-90, 90)
    & df["lon"].between(-180, 180)
]

# 按船舶 + 時間排序
df = df.sort_values(
    ["mmsi", "timestamp"]
).reset_index(drop=True)


# ============================================================
# 6. Haversine 距離計算
# ============================================================

def haversine_km(lat1, lon1, lat2, lon2):
    earth_radius_km = 6371.0088

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(delta_lon / 2) ** 2
    )

    c = 2 * np.arctan2(
        np.sqrt(a),
        np.sqrt(1 - a)
    )

    return earth_radius_km * c


# 找每艘船上一個位置
df["prev_lat"] = df.groupby("mmsi")["lat"].shift()
df["prev_lon"] = df.groupby("mmsi")["lon"].shift()

df["segment_km"] = haversine_km(
    df["prev_lat"],
    df["prev_lon"],
    df["lat"],
    df["lon"],
)

df["segment_km"] = df["segment_km"].fillna(0)

# 每艘船累積行駛距離
df["cumulative_km"] = df.groupby("mmsi")[
    "segment_km"
].cumsum()


# ============================================================
# 7. 顯示基本結果
# ============================================================

number_of_vessels = df["mmsi"].nunique()
total_distance = df["segment_km"].sum()

print()
print("=== DATA SUMMARY ===")
print(f"Valid rows: {len(df)}")
print(f"Number of vessels: {number_of_vessels}")
print(f"Start time: {df['timestamp'].min()}")
print(f"End time: {df['timestamp'].max()}")
print(f"Total distance: {total_distance:.3f} km")


# ============================================================
# 8. 儲存整理過的資料
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(f"Cleaned CSV saved to:")
print(OUTPUT_FILE)


# ============================================================
# 9. 畫船舶軌跡
# ============================================================

fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(
    df["lon"],
    df["lat"],
    marker="o",
    label="AIS trajectory",
)

ax.scatter(
    df.iloc[0]["lon"],
    df.iloc[0]["lat"],
    s=100,
    label="Start",
)

ax.scatter(
    df.iloc[-1]["lon"],
    df.iloc[-1]["lat"],
    s=100,
    label="End",
)

ax.set_title("AIS Smoke Test - Vessel Trajectory")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")

ax.grid(True)
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURE_FILE,
    dpi=150,
)

plt.close(fig)

print(f"Trajectory figure saved to:")
print(FIGURE_FILE)

print()
print("=== AIS SMOKE TEST PASSED ===")