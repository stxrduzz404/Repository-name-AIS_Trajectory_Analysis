from pathlib import Path

import pandas as pd


# NOAA Marine Cadastre 欄位
# ↓
# 本專案統一欄位
NOAA_COLUMN_MAP = {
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


# 一定要存在的 NOAA 欄位
REQUIRED_COLUMNS = {
    "BaseDateTime",
    "MMSI",
    "LAT",
    "LON",
    "SOG",
    "COG",
}


def load_noaa_vessel(
    csv_path: str | Path,
    mmsi: int,
    chunksize: int = 500_000,
) -> pd.DataFrame:
    """
    從 NOAA AIS CSV 中抽取指定 MMSI，
    並轉換成專案統一欄位格式。

    Parameters
    ----------
    csv_path:
        NOAA AIS CSV 檔案路徑。

    mmsi:
        要抽取的船舶 MMSI。

    chunksize:
        每次讀取的資料筆數。
        使用分塊讀取，避免大型 AIS CSV 一次全部載入記憶體。

    Returns
    -------
    pd.DataFrame
        已轉換成專案統一 schema 的 AIS DataFrame。
    """

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"找不到 NOAA AIS 檔案：{csv_path}")

    # 先只讀取表頭
    available_columns = pd.read_csv(csv_path, nrows=0).columns.tolist()

    # 檢查必要欄位
    missing_columns = REQUIRED_COLUMNS - set(available_columns)

    if missing_columns:
        raise ValueError(
            f"NOAA AIS 缺少必要欄位：{sorted(missing_columns)}"
        )

    # 只讀我們需要、而且實際存在的欄位
    columns_to_read = [
        column
        for column in NOAA_COLUMN_MAP
        if column in available_columns
    ]

    matched_chunks = []

    # 大型 AIS 檔案採分塊讀取
    for chunk in pd.read_csv(
        csv_path,
        usecols=columns_to_read,
        chunksize=chunksize,
    ):
        chunk_mmsi = pd.to_numeric(
            chunk["MMSI"],
            errors="coerce",
        )

        vessel_chunk = chunk.loc[
            chunk_mmsi == int(mmsi)
        ].copy()

        if not vessel_chunk.empty:
            matched_chunks.append(vessel_chunk)

    if not matched_chunks:
        raise ValueError(
            f"在 {csv_path.name} 中找不到 MMSI {mmsi}"
        )

    df = pd.concat(
        matched_chunks,
        ignore_index=True,
    )

    # NOAA schema → 專案 schema
    df = df.rename(columns=NOAA_COLUMN_MAP)

    # 基本型態轉換
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        utc=True,
    )

    df["mmsi"] = pd.to_numeric(
        df["mmsi"],
        errors="coerce",
    ).astype("Int64")

    numeric_columns = [
        "lat",
        "lon",
        "sog",
        "cog",
        "heading",
        "vessel_type",
        "status",
        "length",
        "width",
        "draft",
        "cargo",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    if "vessel_name" in df.columns:
        df["vessel_name"] = (
            df["vessel_name"]
            .astype("string")
            .str.strip()
        )

    return df