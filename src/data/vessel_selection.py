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