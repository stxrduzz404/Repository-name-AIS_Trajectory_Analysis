
from __future__ import annotations

from pathlib import Path
import json

import pandas as pd


KEY_PATH = Path(
    "data/processed/noaa/2018/"
    "final_v3_blinded_manual_review/"
    "review_key_DO_NOT_OPEN.csv"
)

OUTPUT_DIR = Path("reports/tables")

LABELS_OUTPUT = (
    OUTPUT_DIR
    / "final_v3_dynamic_blind_review_labels.csv"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "final_v3_dynamic_blind_review_summary.csv"
)

SUMMARY_JSON_OUTPUT = (
    OUTPUT_DIR
    / "final_v3_dynamic_blind_review_summary.json"
)


DYNAMIC_REVIEW_LABELS = {
    1: ("IRREGULAR", "ARTIFACT"),
    2: ("PLAUSIBLE", "CLEAN"),
    3: ("IRREGULAR", "ARTIFACT"),
    4: ("NORMAL", "ARTIFACT"),
    5: ("PLAUSIBLE", "CLEAN"),
    6: ("NORMAL", "ARTIFACT"),
    7: ("NORMAL", "ARTIFACT"),
    8: ("NORMAL", "ARTIFACT"),
    9: ("PLAUSIBLE", "CLEAN"),
    10: ("NORMAL", "ARTIFACT"),
    11: ("NORMAL", "ARTIFACT"),
    12: ("NORMAL", "ARTIFACT"),
    13: ("IRREGULAR", "CLEAN"),
    14: ("IRREGULAR", "CLEAN"),
    15: ("NORMAL", "ARTIFACT"),
    16: ("PLAUSIBLE", "CLEAN"),
    17: ("IRREGULAR", "CLEAN"),
    18: ("IRREGULAR", "CLEAN"),
    19: ("NORMAL", "ARTIFACT"),
    20: ("IRREGULAR", "CLEAN"),
    21: ("NORMAL", "ARTIFACT"),
    22: ("NORMAL", "CLEAN"),
    23: ("PLAUSIBLE", "CLEAN"),
    24: ("NORMAL", "ARTIFACT"),
    25: ("NORMAL", "CLEAN"),
    26: ("NORMAL", "ARTIFACT"),
    27: ("IRREGULAR", "CLEAN"),
    28: ("NORMAL", "CLEAN"),
    29: ("IRREGULAR", "CLEAN"),
    30: ("NORMAL", "ARTIFACT"),
    31: ("NORMAL", "ARTIFACT"),
    32: ("IRREGULAR", "CLEAN"),
    33: ("IRREGULAR", "CLEAN"),
    34: ("NORMAL", "ARTIFACT"),
    35: ("IRREGULAR", "CLEAN"),
    36: ("NORMAL", "ARTIFACT"),
    37: ("NORMAL", "ARTIFACT"),
    38: ("NORMAL", "ARTIFACT"),
    39: ("NORMAL", "ARTIFACT"),
    40: ("NORMAL", "ARTIFACT"),
    41: ("NORMAL", "ARTIFACT"),
    42: ("IRREGULAR", "CLEAN"),
    43: ("PLAUSIBLE", "CLEAN"),
    44: ("IRREGULAR", "CLEAN"),
    45: ("NORMAL", "ARTIFACT"),
    46: ("PLAUSIBLE", "CLEAN"),
    47: ("IRREGULAR", "CLEAN"),
    48: ("NORMAL", "ARTIFACT"),
    49: ("NORMAL", "ARTIFACT"),
    50: ("PLAUSIBLE", "CLEAN"),
    51: ("NORMAL", "ARTIFACT"),
    52: ("IRREGULAR", "CLEAN"),
    53: ("NORMAL", "ARTIFACT"),
    54: ("IRREGULAR", "ARTIFACT"),
    55: ("IRREGULAR", "CLEAN"),
    56: ("NORMAL", "ARTIFACT"),
    57: ("IRREGULAR", "ARTIFACT"),
    58: ("PLAUSIBLE", "CLEAN"),
    59: ("NORMAL", "ARTIFACT"),
    60: ("NORMAL", "ARTIFACT"),
}


def build_dynamic_review_results() -> None:
    if not KEY_PATH.exists():
        raise FileNotFoundError(
            f"Review key not found: {KEY_PATH}"
        )

    key = pd.read_csv(KEY_PATH)

    required_columns = {
        "case_id",
        "review_group",
        "segment_id",
        "mmsi",
        "ensemble_anomaly_percentile",
    }

    missing = required_columns - set(key.columns)

    if missing:
        raise ValueError(
            f"Review key missing columns: {sorted(missing)}"
        )

    if len(key) != 60:
        raise RuntimeError(
            f"Expected 60 review cases, found {len(key)}."
        )

    labels = pd.DataFrame(
        [
            {
                "case_id": f"CASE_{case_number:03d}",
                "dynamic_behavior_label": behavior,
                "data_quality_label": quality,
            }
            for case_number, (behavior, quality)
            in sorted(DYNAMIC_REVIEW_LABELS.items())
        ]
    )

    result = key.merge(
        labels,
        on="case_id",
        how="left",
        validate="one_to_one",
    )

    if result[
        [
            "dynamic_behavior_label",
            "data_quality_label",
        ]
    ].isna().any().any():
        raise RuntimeError(
            "Some dynamic review labels were not merged."
        )

    result["review_source"] = (
        "AI-assisted blinded review"
    )

    result["human_confirmed"] = False

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        LABELS_OUTPUT,
        index=False,
    )

    rows = []

    group_order = [
        "TOP",
        "MIDDLE",
        "BOTTOM",
    ]

    for group in group_order:
        group_df = result.loc[
            result["review_group"].eq(group)
        ].copy()

        if len(group_df) != 20:
            raise RuntimeError(
                f"{group} expected 20 cases, "
                f"found {len(group_df)}."
            )

        irregular = int(
            group_df[
                "dynamic_behavior_label"
            ].eq("IRREGULAR").sum()
        )

        plausible = int(
            group_df[
                "dynamic_behavior_label"
            ].eq("PLAUSIBLE").sum()
        )

        normal = int(
            group_df[
                "dynamic_behavior_label"
            ].eq("NORMAL").sum()
        )

        clean = int(
            group_df[
                "data_quality_label"
            ].eq("CLEAN").sum()
        )

        artifact = int(
            group_df[
                "data_quality_label"
            ].eq("ARTIFACT").sum()
        )

        rows.append(
            {
                "review_group": group,
                "cases": len(group_df),
                "irregular_count": irregular,
                "irregular_pct": irregular / len(group_df) * 100,
                "plausible_count": plausible,
                "plausible_pct": plausible / len(group_df) * 100,
                "normal_count": normal,
                "normal_pct": normal / len(group_df) * 100,
                "clean_count": clean,
                "clean_pct": clean / len(group_df) * 100,
                "artifact_count": artifact,
                "artifact_pct": artifact / len(group_df) * 100,
            }
        )

    summary = pd.DataFrame(rows)

    summary.to_csv(
        SUMMARY_OUTPUT,
        index=False,
    )

    payload = {
        "review_method": "AI-assisted blinded dynamic review",
        "human_confirmed": False,
        "total_cases": int(len(result)),
        "group_size": 20,
        "overall_behavior": (
            result[
                "dynamic_behavior_label"
            ]
            .value_counts()
            .to_dict()
        ),
        "overall_data_quality": (
            result[
                "data_quality_label"
            ]
            .value_counts()
            .to_dict()
        ),
        "group_summary": summary.to_dict(
            orient="records"
        ),
    }

    with open(
        SUMMARY_JSON_OUTPUT,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(
        "=== FINAL V3 DYNAMIC BLIND REVIEW RESULTS ==="
    )

    print(
        f"Cases = {len(result)}"
    )

    print()

    print(
        summary.to_string(
            index=False
        )
    )

    print()

    print(
        "Overall behavior:"
    )

    print(
        result[
            "dynamic_behavior_label"
        ]
        .value_counts()
        .to_string()
    )

    print()

    print(
        "Overall data quality:"
    )

    print(
        result[
            "data_quality_label"
        ]
        .value_counts()
        .to_string()
    )

    print()

    print(
        f"Labels  = {LABELS_OUTPUT}"
    )

    print(
        f"Summary = {SUMMARY_OUTPUT}"
    )

    print(
        f"JSON    = {SUMMARY_JSON_OUTPUT}"
    )


if __name__ == "__main__":
    build_dynamic_review_results()
