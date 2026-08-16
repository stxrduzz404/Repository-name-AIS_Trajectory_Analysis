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
        raise FileNotFoundError(
            f"找不到 NOAA AIS 檔案：{csv_path}"
        )

    # ---------------------------------------------------------
    # 1. Read header and validate schema
    # ---------------------------------------------------------
    available_columns = pd.read_csv(
        csv_path,
        nrows=0,
    ).columns.tolist()

    missing_columns = (
        REQUIRED_COLUMNS - set(available_columns)
    )

    if missing_columns:
        raise ValueError(
            f"NOAA AIS 缺少必要欄位："
            f"{sorted(missing_columns)}"
        )

    # 只讀本專案需要且實際存在的欄位
    columns_to_read = [
        column
        for column in NOAA_COLUMN_MAP
        if column in available_columns
    ]

    matched_chunks = []

    # ---------------------------------------------------------
    # 2. Chunked vessel extraction
    # ---------------------------------------------------------
    for chunk in pd.read_csv(
        csv_path,
        usecols=columns_to_read,
        chunksize=chunksize,
        low_memory=False,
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

    # ---------------------------------------------------------
    # 3. NOAA schema -> project schema
    # ---------------------------------------------------------
    df = df.rename(
        columns=NOAA_COLUMN_MAP
    )

    # ---------------------------------------------------------
    # 4. Normalize data types
    # ---------------------------------------------------------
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

    # VesselType 是 AIS 類別代碼。
    # 使用 nullable Int64，
    # 避免缺值造成 int64 / float64 schema 不一致。
    if "vessel_type" in df.columns:
        df["vessel_type"] = (
            pd.to_numeric(
                df["vessel_type"],
                errors="coerce",
            )
            .astype("Int64")
        )

    if "vessel_name" in df.columns:
        df["vessel_name"] = (
            df["vessel_name"]
            .astype("string")
            .str.strip()
        )

    return df


def extract_candidate_vessels(
    csv_path: str | Path,
    candidate_path: str | Path,
    output_dir: str | Path,
    chunksize: int = 500_000,
):
    """
    從大型 NOAA AIS CSV 中抽取所有 candidate MMSI records，
    並分批儲存為 Parquet dataset。

    Parameters
    ----------
    csv_path:
        NOAA AIS 原始 CSV。

    candidate_path:
        Candidate vessel CSV，
        必須包含 mmsi 欄位。

    output_dir:
        Parquet parts 輸出資料夾。

    chunksize:
        每次從 NOAA CSV 讀取的資料筆數。

    Returns
    -------
    dict
        Extraction summary。
    """

    csv_path = Path(csv_path)
    candidate_path = Path(candidate_path)
    output_dir = Path(output_dir)

    # ---------------------------------------------------------
    # 1. Validate input files
    # ---------------------------------------------------------
    if not csv_path.exists():
        raise FileNotFoundError(
            f"找不到 NOAA AIS 檔案：{csv_path}"
        )

    if not candidate_path.exists():
        raise FileNotFoundError(
            f"找不到 candidate vessel 檔案："
            f"{candidate_path}"
        )

    # ---------------------------------------------------------
    # 2. Check NOAA schema
    # ---------------------------------------------------------
    available_columns = pd.read_csv(
        csv_path,
        nrows=0,
    ).columns.tolist()

    missing_columns = (
        REQUIRED_COLUMNS - set(available_columns)
    )

    if missing_columns:
        raise ValueError(
            f"NOAA AIS 缺少必要欄位："
            f"{sorted(missing_columns)}"
        )

    # 只讀本專案需要且實際存在的 NOAA 欄位
    columns_to_read = [
        column
        for column in NOAA_COLUMN_MAP
        if column in available_columns
    ]

    # 最終專案欄位順序
    project_columns = [
        NOAA_COLUMN_MAP[column]
        for column in columns_to_read
    ]

    # ---------------------------------------------------------
    # 3. Load candidate MMSI list
    # ---------------------------------------------------------
    candidate_df = pd.read_csv(
        candidate_path,
        usecols=["mmsi"],
    )

    candidate_mmsi = set(
        pd.to_numeric(
            candidate_df["mmsi"],
            errors="coerce",
        )
        .dropna()
        .astype("int64")
        .tolist()
    )

    print(
        "=== CANDIDATE MULTI-VESSEL EXTRACTION ==="
    )
    print(
        f"Candidate MMSI = {len(candidate_mmsi):,}"
    )
    print(
        f"Input file     = {csv_path}"
    )
    print(
        f"Output dir     = {output_dir}"
    )
    print()

    # ---------------------------------------------------------
    # 4. Prepare output directory
    # ---------------------------------------------------------
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    existing_files = list(
        output_dir.glob("part-*.parquet")
    )

    if existing_files:
        raise FileExistsError(
            f"Output directory already contains "
            f"{len(existing_files)} parquet files: "
            f"{output_dir}"
        )

    # ---------------------------------------------------------
    # 5. Chunked extraction
    # ---------------------------------------------------------
    total_rows = 0
    selected_rows = 0
    part_number = 0

    seen_mmsi = set()

    reader = pd.read_csv(
        csv_path,
        usecols=columns_to_read,
        chunksize=chunksize,
        low_memory=False,
    )

    for chunk_number, chunk in enumerate(
        reader,
        start=1,
    ):
        total_rows += len(chunk)

        if "MMSI" not in chunk.columns:
            raise KeyError(
                "NOAA CSV does not contain "
                "required column: MMSI"
            )

        # -----------------------------------------------------
        # Filter candidate MMSI
        # -----------------------------------------------------
        mmsi_numeric = pd.to_numeric(
            chunk["MMSI"],
            errors="coerce",
        )

        mask = mmsi_numeric.isin(
            candidate_mmsi
        )

        selected = chunk.loc[
            mask
        ].copy()

        if selected.empty:
            print(
                f"Chunk {chunk_number:02d} | "
                f"read = {len(chunk):,} | "
                f"kept = 0"
            )
            continue

        # -----------------------------------------------------
        # NOAA schema -> project schema
        # -----------------------------------------------------
        selected = selected.rename(
            columns=NOAA_COLUMN_MAP
        )

        # -----------------------------------------------------
        # Normalize data types
        # -----------------------------------------------------

        # NOAA BaseDateTime 為 UTC，
        # 統一使用 timezone-aware datetime。
        if "timestamp" in selected.columns:
            selected["timestamp"] = pd.to_datetime(
                selected["timestamp"],
                errors="coerce",
                utc=True,
            )

        # MMSI 固定使用 nullable integer
        selected["mmsi"] = (
            pd.to_numeric(
                selected["mmsi"],
                errors="coerce",
            )
            .astype("Int64")
        )

        numeric_columns = [
            "lat",
            "lon",
            "sog",
            "cog",
            "heading",
            "status",
            "length",
            "width",
            "draft",
            "cargo",
        ]

        for column in numeric_columns:
            if column in selected.columns:
                selected[column] = pd.to_numeric(
                    selected[column],
                    errors="coerce",
                )

        # VesselType 是整數類別代碼。
        # nullable Int64 可同時保留整數與缺值，
        # 避免不同 chunk 產生不同 Parquet schema。
        if "vessel_type" in selected.columns:
            selected["vessel_type"] = (
                pd.to_numeric(
                    selected["vessel_type"],
                    errors="coerce",
                )
                .astype("Int64")
            )

        if "vessel_name" in selected.columns:
            selected["vessel_name"] = (
                selected["vessel_name"]
                .astype("string")
                .str.strip()
            )

        # 固定輸出欄位順序
        selected = selected[
            project_columns
        ]

        # -----------------------------------------------------
        # Track MMSI
        # -----------------------------------------------------
        seen_mmsi.update(
            selected["mmsi"]
            .dropna()
            .astype("int64")
            .unique()
            .tolist()
        )

        # -----------------------------------------------------
        # 6. Write current chunk to Parquet
        # -----------------------------------------------------
        output_path = (
            output_dir
            / f"part-{part_number:05d}.parquet"
        )

        selected.to_parquet(
            output_path,
            index=False,
            engine="pyarrow",
            compression="snappy",
        )

        selected_rows += len(selected)

        print(
            f"Chunk {chunk_number:02d} | "
            f"read = {len(chunk):,} | "
            f"kept = {len(selected):,} | "
            f"file = {output_path.name}"
        )

        part_number += 1

    # ---------------------------------------------------------
    # 7. Final summary
    # ---------------------------------------------------------
    print()
    print(
        "=== EXTRACTION COMPLETE ==="
    )
    print(
        f"Total raw rows       = "
        f"{total_rows:,}"
    )
    print(
        f"Candidate rows       = "
        f"{selected_rows:,}"
    )
    print(
        f"Candidate MMSI input = "
        f"{len(candidate_mmsi):,}"
    )
    print(
        f"Candidate MMSI found = "
        f"{len(seen_mmsi):,}"
    )
    print(
        f"Parquet files        = "
        f"{part_number:,}"
    )
    print(
        f"Output               = "
        f"{output_dir}"
    )

    missing_mmsi = (
        candidate_mmsi - seen_mmsi
    )

    if missing_mmsi:
        print(
            f"WARNING: "
            f"{len(missing_mmsi):,} "
            f"candidate MMSI were not found."
        )
    else:
        print(
            "All candidate MMSI were found."
        )

    return {
        "total_rows": total_rows,
        "selected_rows": selected_rows,
        "candidate_mmsi": len(
            candidate_mmsi
        ),
        "found_mmsi": len(
            seen_mmsi
        ),
        "parquet_files": part_number,
    }