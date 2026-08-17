from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    ROOT
    / "data"
    / "processed"
    / "noaa"
    / "2018"
)

TABLE_DIR = (
    ROOT
    / "reports"
    / "tables"
)

FIGURE_DIR = (
    ROOT
    / "reports"
    / "figures"
    / "final_v3"
)


V1_PATH = (
    DATA_DIR
    / "anomaly_detection_baseline_v1_2018_01_01.csv"
)

V2_PATH = (
    DATA_DIR
    / "anomaly_detection_behavior_v2_2018_01_01.csv"
)

V3_PATH = (
    DATA_DIR
    / "anomaly_detection_dynamic_v3_2018_01_01.csv"
)

DYNAMIC_REVIEW_PATH = (
    TABLE_DIR
    / "final_v3_dynamic_blind_review_summary.csv"
)


KNOWN_FALSE_POSITIVE_CASES = [
    "249324000_0008",
    "367098340_0001",
    "366943960_0001",
    "367101920_0001",
    "367719710_0001",
    "367719710_0002",
]


def save_figure(
    fig,
    filename: str,
) -> None:
    output_path = (
        FIGURE_DIR
        / filename
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Figure = {output_path}"
    )


def load_ranked(
    path: Path,
) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {
        "segment_id",
        "ensemble_anomaly_percentile",
    }

    missing = (
        required
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"{path.name} missing columns: "
            f"{sorted(missing)}"
        )

    return (
        df
        .sort_values(
            "ensemble_anomaly_percentile",
            ascending=False,
        )
        .reset_index(drop=True)
    )


def build_dataset_summary() -> None:
    rows = [
        {
            "metric": "Raw NOAA AIS rows",
            "value": 7_241_776,
            "unit": "rows",
        },
        {
            "metric": "Candidate MMSI",
            "value": 9_736,
            "unit": "vessels",
        },
        {
            "metric": "Cleaned AIS rows",
            "value": 7_049_999,
            "unit": "rows",
        },
        {
            "metric": "Research vessels",
            "value": 9_688,
            "unit": "vessels",
        },
        {
            "metric": "Research trajectory rows",
            "value": 7_022_412,
            "unit": "rows",
        },
        {
            "metric": "Trajectory segments",
            "value": 20_981,
            "unit": "segments",
        },
        {
            "metric": "Model-eligible segments",
            "value": 13_035,
            "unit": "segments",
        },
    ]

    summary = pd.DataFrame(rows)

    output = (
        TABLE_DIR
        / "final_v3_dataset_summary.csv"
    )

    summary.to_csv(
        output,
        index=False,
    )

    print(
        f"Table  = {output}"
    )


def build_model_configuration() -> None:
    config = pd.DataFrame(
        [
            {
                "parameter": "Final model",
                "value": (
                    "Dynamic Behavior "
                    "Anomaly Detection V3"
                ),
            },
            {
                "parameter": "Model features",
                "value": "13",
            },
            {
                "parameter": "Final LOF neighbors",
                "value": "100",
            },
            {
                "parameter": "Model-eligible segments",
                "value": "13035",
            },
            {
                "parameter": "Sensitivity analysis",
                "value": "k=35,100,200",
            },
            {
                "parameter": "Blind review cases",
                "value": "60",
            },
            {
                "parameter": "Review source",
                "value": (
                    "AI-assisted blinded review"
                ),
            },
            {
                "parameter": "Human confirmed",
                "value": "False",
            },
        ]
    )

    output = (
        TABLE_DIR
        / "final_v3_model_configuration.csv"
    )

    config.to_csv(
        output,
        index=False,
    )

    print(
        f"Table  = {output}"
    )


def build_pipeline_figure() -> None:
    labels = [
        "Raw AIS",
        "Cleaned AIS",
        "Research trajectories",
    ]

    values = [
        7_241_776,
        7_049_999,
        7_022_412,
    ]

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    bars = ax.bar(
        labels,
        values,
    )

    ax.set_title(
        "AIS Point-Level Data Processing"
    )

    ax.set_ylabel(
        "Number of AIS rows"
    )

    ax.ticklabel_format(
        style="plain",
        axis="y",
    )

    for bar, value in zip(
        bars,
        values,
    ):
        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            bar.get_height(),
            f"{value:,}",
            ha="center",
            va="bottom",
        )

    save_figure(
        fig,
        "01_pipeline_point_counts.png",
    )


def build_review_figures() -> None:
    summary = pd.read_csv(
        DYNAMIC_REVIEW_PATH
    )

    group_order = [
        "TOP",
        "MIDDLE",
        "BOTTOM",
    ]

    summary = (
        summary
        .set_index("review_group")
        .loc[group_order]
        .reset_index()
    )

    # ----------------------------------------------
    # Behavior review
    # ----------------------------------------------

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    bottom = [
        0.0,
        0.0,
        0.0,
    ]

    columns = [
        (
            "IRREGULAR",
            "irregular_pct",
        ),
        (
            "PLAUSIBLE",
            "plausible_pct",
        ),
        (
            "NORMAL",
            "normal_pct",
        ),
    ]

    for label, column in columns:
        values = (
            summary[column]
            .astype(float)
            .tolist()
        )

        ax.bar(
            group_order,
            values,
            bottom=bottom,
            label=label,
        )

        bottom = [
            x + y
            for x, y
            in zip(
                bottom,
                values,
            )
        ]

    ax.set_ylim(
        0,
        100,
    )

    ax.set_ylabel(
        "Cases (%)"
    )

    ax.set_xlabel(
        "Model-ranked review group"
    )

    ax.set_title(
        "Final V3 Dynamic Behavior "
        "Blinded Review"
    )

    ax.legend()

    save_figure(
        fig,
        "02_dynamic_behavior_review.png",
    )

    # ----------------------------------------------
    # Data quality review
    # ----------------------------------------------

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    bottom = [
        0.0,
        0.0,
        0.0,
    ]

    columns = [
        (
            "CLEAN",
            "clean_pct",
        ),
        (
            "ARTIFACT",
            "artifact_pct",
        ),
    ]

    for label, column in columns:
        values = (
            summary[column]
            .astype(float)
            .tolist()
        )

        ax.bar(
            group_order,
            values,
            bottom=bottom,
            label=label,
        )

        bottom = [
            x + y
            for x, y
            in zip(
                bottom,
                values,
            )
        ]

    ax.set_ylim(
        0,
        100,
    )

    ax.set_ylabel(
        "Cases (%)"
    )

    ax.set_xlabel(
        "Model-ranked review group"
    )

    ax.set_title(
        "Final V3 Dynamic Review "
        "Data Quality"
    )

    ax.legend()

    save_figure(
        fig,
        "03_dynamic_data_quality_review.png",
    )


def build_version_comparison() -> None:
    frames = {
        "V1": load_ranked(
            V1_PATH
        ),
        "V2": load_ranked(
            V2_PATH
        ),
        "V3": load_ranked(
            V3_PATH
        ),
    }

    rank_maps = {}

    for version, df in frames.items():
        rank_maps[version] = {
            str(segment_id): rank
            for rank, segment_id
            in enumerate(
                df["segment_id"],
                start=1,
            )
        }

    # ----------------------------------------------
    # Known false-positive rank table
    # ----------------------------------------------

    rank_rows = []

    for segment_id in (
        KNOWN_FALSE_POSITIVE_CASES
    ):
        rank_rows.append(
            {
                "segment_id": segment_id,
                "V1_rank": (
                    rank_maps[
                        "V1"
                    ].get(
                        segment_id
                    )
                ),
                "V2_rank": (
                    rank_maps[
                        "V2"
                    ].get(
                        segment_id
                    )
                ),
                "V3_rank": (
                    rank_maps[
                        "V3"
                    ].get(
                        segment_id
                    )
                ),
            }
        )

    ranks = pd.DataFrame(
        rank_rows
    )

    rank_output = (
        TABLE_DIR
        / (
            "final_v3_known_false_positive_"
            "rank_shift.csv"
        )
    )

    ranks.to_csv(
        rank_output,
        index=False,
    )

    print(
        f"Table  = {rank_output}"
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    versions = [
        "V1",
        "V2",
        "V3",
    ]

    for _, row in ranks.iterrows():
        values = [
            row["V1_rank"],
            row["V2_rank"],
            row["V3_rank"],
        ]

        ax.plot(
            versions,
            values,
            marker="o",
            label=row["segment_id"],
        )

    ax.set_yscale(
        "log"
    )

    ax.invert_yaxis()

    ax.set_ylabel(
        "Anomaly rank "
        "(lower = more anomalous)"
    )

    ax.set_title(
        "Known False-Positive Rank Shift "
        "Across V1-V3"
    )

    ax.grid(
        alpha=0.3
    )

    ax.legend(
        fontsize=7,
    )

    save_figure(
        fig,
        "04_known_false_positive_rank_shift.png",
    )

    # ----------------------------------------------
    # Top-N overlap
    # ----------------------------------------------

    rows = []

    for top_n in [
        20,
        100,
    ]:
        v1 = set(
            frames[
                "V1"
            ].head(
                top_n
            )["segment_id"]
        )

        v2 = set(
            frames[
                "V2"
            ].head(
                top_n
            )["segment_id"]
        )

        v3 = set(
            frames[
                "V3"
            ].head(
                top_n
            )["segment_id"]
        )

        rows.extend(
            [
                {
                    "comparison": "V1 vs V3",
                    "top_n": top_n,
                    "overlap": len(
                        v1 & v3
                    ),
                },
                {
                    "comparison": "V2 vs V3",
                    "top_n": top_n,
                    "overlap": len(
                        v2 & v3
                    ),
                },
            ]
        )

    overlap = pd.DataFrame(rows)

    overlap_output = (
        TABLE_DIR
        / "final_v3_version_overlap.csv"
    )

    overlap.to_csv(
        overlap_output,
        index=False,
    )

    print(
        f"Table  = {overlap_output}"
    )

    pivot = (
        overlap
        .pivot(
            index="comparison",
            columns="top_n",
            values="overlap",
        )
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    pivot.plot.bar(
        ax=ax,
    )

    ax.set_ylabel(
        "Shared segments"
    )

    ax.set_xlabel(
        ""
    )

    ax.set_title(
        "Top-N Anomaly Overlap "
        "with Final V3"
    )

    ax.legend(
        title="Top N"
    )

    save_figure(
        fig,
        "05_v1_v2_v3_topn_overlap.png",
    )


def main() -> None:
    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    required_paths = [
        V1_PATH,
        V2_PATH,
        V3_PATH,
        DYNAMIC_REVIEW_PATH,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file missing: {path}"
            )

    print(
        "=== FINAL V3 RESULTS PACKAGE ==="
    )

    build_dataset_summary()
    build_model_configuration()
    build_pipeline_figure()
    build_review_figures()
    build_version_comparison()

    print()
    print(
        "=== FINAL V3 RESULTS PACKAGE COMPLETE ==="
    )

    print(
        f"Figures = {FIGURE_DIR}"
    )

    print(
        f"Tables  = {TABLE_DIR}"
    )


if __name__ == "__main__":
    main()