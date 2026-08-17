
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_TRAJECTORY_DIR = Path(
    "data/processed/noaa/2018/model_eligible_trajectory_dataset_v1_2018_01_01"
)

DEFAULT_REVIEW_KEY_PATH = Path(
    "data/processed/noaa/2018/"
    "final_v3_blinded_manual_review/"
    "review_key_DO_NOT_OPEN.csv"
)

DEFAULT_OUTPUT_DIR = Path(
    "data/processed/noaa/2018/"
    "final_v3_dynamic_blind_review"
)


REQUIRED_KEY_COLUMNS = {
    "case_id",
    "segment_id",
}

REQUIRED_TRAJECTORY_COLUMNS = [
    "segment_id",
    "timestamp",
    "lat",
    "lon",
    "sog",
    "cog",
    "time_gap_s",
    "implied_speed_knots",
]


def _prepare_dynamic_steps(
    segment: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add time-domain diagnostic variables for one trajectory segment.

    Added columns
    -------------
    elapsed_minutes
    abs_sog_change_knots
    abs_acceleration_knots_per_min
    course_change_deg
    turn_rate_deg_per_min
    """

    result = (
        segment
        .copy()
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    result["timestamp"] = pd.to_datetime(
        result["timestamp"],
        errors="coerce",
        utc=True,
    )

    numeric_columns = [
        "lat",
        "lon",
        "sog",
        "cog",
        "time_gap_s",
        "implied_speed_knots",
    ]

    for column in numeric_columns:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    first_timestamp = result["timestamp"].min()

    result["elapsed_minutes"] = (
        (
            result["timestamp"]
            - first_timestamp
        )
        .dt.total_seconds()
        / 60.0
    )

    previous_sog = result["sog"].shift(1)
    previous_cog = result["cog"].shift(1)

    gap_minutes = (
        result["time_gap_s"]
        / 60.0
    )

    positive_gap = (
        gap_minutes > 0
    )

    valid_sog_pair = (
        result["sog"].notna()
        & previous_sog.notna()
        & positive_gap
    )

    result["abs_sog_change_knots"] = np.where(
        valid_sog_pair,
        (
            result["sog"]
            - previous_sog
        ).abs(),
        np.nan,
    )

    result[
        "abs_acceleration_knots_per_min"
    ] = np.where(
        valid_sog_pair,
        (
            result["abs_sog_change_knots"]
            / gap_minutes
        ),
        np.nan,
    )

    valid_cog_pair = (
        result["cog"].notna()
        & previous_cog.notna()
        & positive_gap
    )

    raw_course_difference = (
        (
            result["cog"]
            - previous_cog
            + 180.0
        )
        % 360.0
        - 180.0
    )

    result["course_change_deg"] = np.where(
        valid_cog_pair,
        raw_course_difference.abs(),
        np.nan,
    )

    result["turn_rate_deg_per_min"] = np.where(
        valid_cog_pair,
        (
            result["course_change_deg"]
            / gap_minutes
        ),
        np.nan,
    )

    return result


def _plot_trajectory(
    ax,
    segment: pd.DataFrame,
) -> None:
    ax.plot(
        segment["lon"],
        segment["lat"],
        marker=".",
        linewidth=1.0,
        markersize=2.5,
    )

    ax.scatter(
        segment.iloc[0]["lon"],
        segment.iloc[0]["lat"],
        marker="o",
        s=45,
        label="Start",
    )

    ax.scatter(
        segment.iloc[-1]["lon"],
        segment.iloc[-1]["lat"],
        marker="X",
        s=55,
        label="End",
    )

    ax.set_title("Trajectory")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)


def _plot_speed_comparison(
    ax,
    segment: pd.DataFrame,
) -> None:
    ax.plot(
        segment["elapsed_minutes"],
        segment["sog"],
        linewidth=1.0,
        label="Reported SOG",
    )

    ax.plot(
        segment["elapsed_minutes"],
        segment["implied_speed_knots"],
        linewidth=1.0,
        label="Implied speed",
    )

    ax.set_title("Reported SOG vs Implied Speed")
    ax.set_xlabel("Elapsed minutes")
    ax.set_ylabel("Speed (knots)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)


def _plot_speed_change(
    ax,
    segment: pd.DataFrame,
) -> None:
    line1 = ax.plot(
        segment["elapsed_minutes"],
        segment["abs_sog_change_knots"],
        linewidth=1.0,
        label="|ΔSOG|",
    )

    ax.set_title("|ΔSOG| and Acceleration")
    ax.set_xlabel("Elapsed minutes")
    ax.set_ylabel("|ΔSOG| (knots)")
    ax.grid(alpha=0.3)

    ax2 = ax.twinx()

    line2 = ax2.plot(
        segment["elapsed_minutes"],
        segment[
            "abs_acceleration_knots_per_min"
        ],
        linewidth=1.0,
        label="Acceleration magnitude",
    )

    ax2.set_ylabel(
        "Acceleration (knots/min)"
    )

    lines = line1 + line2
    labels = [
        line.get_label()
        for line in lines
    ]

    ax.legend(
        lines,
        labels,
        fontsize=7,
        loc="upper right",
    )


def _plot_turn_dynamics(
    ax,
    segment: pd.DataFrame,
) -> None:
    line1 = ax.plot(
        segment["elapsed_minutes"],
        segment["course_change_deg"],
        linewidth=1.0,
        label="Course change",
    )

    ax.set_title("Course Change and Turn Rate")
    ax.set_xlabel("Elapsed minutes")
    ax.set_ylabel("Course change (deg)")
    ax.grid(alpha=0.3)

    ax2 = ax.twinx()

    line2 = ax2.plot(
        segment["elapsed_minutes"],
        segment["turn_rate_deg_per_min"],
        linewidth=1.0,
        label="Turn rate",
    )

    ax2.set_ylabel("Turn rate (deg/min)")

    lines = line1 + line2
    labels = [
        line.get_label()
        for line in lines
    ]

    ax.legend(
        lines,
        labels,
        fontsize=7,
        loc="upper right",
    )


def _draw_case_row(
    axes,
    case_id: str,
    segment: pd.DataFrame,
) -> None:
    """
    Draw one blinded case across four axes.
    """

    _plot_trajectory(
        axes[0],
        segment,
    )

    _plot_speed_comparison(
        axes[1],
        segment,
    )

    _plot_speed_change(
        axes[2],
        segment,
    )

    _plot_turn_dynamics(
        axes[3],
        segment,
    )

    axes[0].text(
        0.0,
        1.18,
        (
            f"{case_id} | "
            f"{len(segment):,} points"
        ),
        transform=axes[0].transAxes,
        fontsize=11,
        fontweight="bold",
        va="bottom",
    )


def build_dynamic_blind_review_panels(
    trajectory_dir: str | Path = DEFAULT_TRAJECTORY_DIR,
    review_key_path: str | Path = DEFAULT_REVIEW_KEY_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    cases_per_sheet: int = 3,
) -> None:
    """
    Build blinded dynamic-review panels for the 60-case evaluation set.

    Important
    ---------
    The review key is used internally only to map CASE IDs to segment IDs.
    Generated figures never display:
    - review group
    - anomaly score
    - MMSI
    - vessel name
    - vessel type

    Each case contains:
    1. trajectory geometry
    2. reported SOG vs implied speed
    3. |ΔSOG| and acceleration magnitude
    4. course change and turn rate

    Outputs
    -------
    panels/
        One 2x2 PNG per blinded case.

    contact_sheets/
        Multiple sheets with `cases_per_sheet` cases per sheet.
        Default: 3 cases/sheet -> 20 sheets for 60 cases.
    """

    trajectory_dir = Path(
        trajectory_dir
    )

    review_key_path = Path(
        review_key_path
    )

    output_dir = Path(
        output_dir
    )

    panel_dir = (
        output_dir
        / "panels"
    )

    contact_sheet_dir = (
        output_dir
        / "contact_sheets"
    )

    if not trajectory_dir.exists():
        raise FileNotFoundError(
            "Trajectory directory not found: "
            f"{trajectory_dir}"
        )

    if not review_key_path.exists():
        raise FileNotFoundError(
            "Review key not found: "
            f"{review_key_path}"
        )

    if cases_per_sheet <= 0:
        raise ValueError(
            "cases_per_sheet must be positive."
        )

    key = pd.read_csv(
        review_key_path
    )

    missing_key_columns = (
        REQUIRED_KEY_COLUMNS
        - set(key.columns)
    )

    if missing_key_columns:
        raise ValueError(
            "Review key missing columns: "
            f"{sorted(missing_key_columns)}"
        )

    if len(key) != 60:
        raise RuntimeError(
            "Expected 60 blinded cases, "
            f"found {len(key)}."
        )

    if key["case_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate case_id in review key."
        )

    if key["segment_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate segment_id in review key."
        )

    key = (
        key[
            [
                "case_id",
                "segment_id",
            ]
        ]
        .copy()
    )

    key["case_id"] = (
        key["case_id"]
        .astype(str)
    )

    key["segment_id"] = (
        key["segment_id"]
        .astype(str)
    )

    target_ids = set(
        key["segment_id"]
    )

    input_files = sorted(
        trajectory_dir.glob(
            "part-*.parquet"
        )
    )

    if not input_files:
        raise FileNotFoundError(
            "No part-*.parquet files found in "
            f"{trajectory_dir}"
        )

    print(
        "=== DYNAMIC BLIND REVIEW PANELS ==="
    )

    print(
        f"Review cases      = {len(key)}"
    )

    print(
        f"Trajectory files  = {len(input_files)}"
    )

    print(
        f"Cases per sheet   = {cases_per_sheet}"
    )

    print()

    # --------------------------------------------------
    # 1. Collect the 60 target segments
    # --------------------------------------------------

    matched_parts = []

    for file_number, input_file in enumerate(
        input_files,
        start=1,
    ):

        df = pd.read_parquet(
            input_file,
            columns=REQUIRED_TRAJECTORY_COLUMNS,
        )

        df["segment_id"] = (
            df["segment_id"]
            .astype(str)
        )

        mask = (
            df["segment_id"]
            .isin(target_ids)
        )

        if mask.any():
            matched_parts.append(
                df.loc[
                    mask
                ].copy()
            )

        print(
            f"Read "
            f"{file_number:02d}/"
            f"{len(input_files):02d} | "
            f"{input_file.name} | "
            f"matched rows = "
            f"{int(mask.sum()):,}"
        )

        del df

    if not matched_parts:
        raise RuntimeError(
            "No blinded review segments found."
        )

    points = pd.concat(
        matched_parts,
        ignore_index=True,
    )

    found_ids = set(
        points[
            "segment_id"
        ]
        .astype(str)
        .unique()
    )

    missing_ids = (
        target_ids
        - found_ids
    )

    if missing_ids:
        raise RuntimeError(
            "Missing blinded segments: "
            f"{sorted(missing_ids)}"
        )

    if found_ids != target_ids:
        raise RuntimeError(
            "Unexpected segment IDs were collected."
        )

    # --------------------------------------------------
    # 2. Prepare one dynamic DataFrame per CASE
    # --------------------------------------------------

    cases = {}

    for _, row in key.iterrows():

        case_id = str(
            row["case_id"]
        )

        segment_id = str(
            row["segment_id"]
        )

        segment = (
            points.loc[
                points[
                    "segment_id"
                ]
                .astype(str)
                .eq(segment_id)
            ]
            .copy()
        )

        if segment.empty:
            raise RuntimeError(
                f"No points found for {case_id}."
            )

        cases[
            case_id
        ] = (
            _prepare_dynamic_steps(
                segment
            )
        )

    # --------------------------------------------------
    # 3. Individual 2x2 panels
    # --------------------------------------------------

    panel_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    existing_panels = list(
        panel_dir.glob(
            "CASE_*.png"
        )
    )

    if existing_panels:
        raise FileExistsError(
            "Panel directory already contains "
            f"{len(existing_panels)} CASE PNG files: "
            f"{panel_dir}"
        )

    for case_number, case_id in enumerate(
        key["case_id"],
        start=1,
    ):

        segment = cases[
            case_id
        ]

        fig, axes = plt.subplots(
            2,
            2,
            figsize=(13, 9),
        )

        axes = axes.flatten()

        _plot_trajectory(
            axes[0],
            segment,
        )

        _plot_speed_comparison(
            axes[1],
            segment,
        )

        _plot_speed_change(
            axes[2],
            segment,
        )

        _plot_turn_dynamics(
            axes[3],
            segment,
        )

        fig.suptitle(
            (
                f"{case_id} | "
                f"{len(segment):,} trajectory points"
            ),
            fontsize=15,
            fontweight="bold",
        )

        fig.tight_layout(
            rect=[
                0,
                0,
                1,
                0.96,
            ]
        )

        output_path = (
            panel_dir
            / f"{case_id}.png"
        )

        fig.savefig(
            output_path,
            dpi=180,
            bbox_inches="tight",
        )

        plt.close(
            fig
        )

        print(
            f"Panel "
            f"{case_number:02d}/"
            f"{len(key):02d} | "
            f"{case_id} | "
            f"points = {len(segment):,}"
        )

    # --------------------------------------------------
    # 4. Dynamic contact sheets
    #    One case per row, four diagnostics per case.
    # --------------------------------------------------

    contact_sheet_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    existing_sheets = list(
        contact_sheet_dir.glob(
            "dynamic_review_sheet_*.png"
        )
    )

    if existing_sheets:
        raise FileExistsError(
            "Contact-sheet directory already contains "
            f"{len(existing_sheets)} PNG files: "
            f"{contact_sheet_dir}"
        )

    case_ids = (
        key["case_id"]
        .tolist()
    )

    total_sheets = (
        len(case_ids)
        + cases_per_sheet
        - 1
    ) // cases_per_sheet

    for sheet_number in range(
        total_sheets
    ):

        start_index = (
            sheet_number
            * cases_per_sheet
        )

        end_index = min(
            start_index
            + cases_per_sheet,
            len(case_ids),
        )

        sheet_case_ids = (
            case_ids[
                start_index:end_index
            ]
        )

        fig, axes = plt.subplots(
            cases_per_sheet,
            4,
            figsize=(
                22,
                4.7 * cases_per_sheet,
            ),
            squeeze=False,
        )

        for row_number in range(
            cases_per_sheet
        ):

            if (
                row_number
                >= len(
                    sheet_case_ids
                )
            ):
                for axis in axes[
                    row_number
                ]:
                    axis.axis(
                        "off"
                    )
                continue

            case_id = (
                sheet_case_ids[
                    row_number
                ]
            )

            segment = cases[
                case_id
            ]

            _draw_case_row(
                axes[
                    row_number
                ],
                case_id,
                segment,
            )

        fig.suptitle(
            (
                "Dynamic Blinded Review "
                f"Sheet "
                f"{sheet_number + 1:02d}"
            ),
            fontsize=17,
            fontweight="bold",
        )

        fig.tight_layout(
            rect=[
                0,
                0,
                1,
                0.975,
            ]
        )

        sheet_path = (
            contact_sheet_dir
            / (
                "dynamic_review_sheet_"
                f"{sheet_number + 1:02d}.png"
            )
        )

        fig.savefig(
            sheet_path,
            dpi=160,
            bbox_inches="tight",
        )

        plt.close(
            fig
        )

        print(
            f"Sheet "
            f"{sheet_number + 1:02d}/"
            f"{total_sheets:02d} | "
            f"cases = "
            f"{len(sheet_case_ids)} | "
            f"file = {sheet_path.name}"
        )

    # --------------------------------------------------
    # 5. Final integrity
    # --------------------------------------------------

    output_panels = sorted(
        panel_dir.glob(
            "CASE_*.png"
        )
    )

    output_sheets = sorted(
        contact_sheet_dir.glob(
            "dynamic_review_sheet_*.png"
        )
    )

    if len(output_panels) != 60:
        raise RuntimeError(
            "Expected 60 individual panels, "
            f"found {len(output_panels)}."
        )

    if len(output_sheets) != total_sheets:
        raise RuntimeError(
            "Dynamic contact-sheet count mismatch."
        )

    print()

    print(
        "=== DYNAMIC BLIND REVIEW COMPLETE ==="
    )

    print(
        f"Cases         = {len(key)}"
    )

    print(
        f"Panels        = {len(output_panels)}"
    )

    print(
        f"Contact sheets= {len(output_sheets)}"
    )

    print(
        f"Panel dir     = {panel_dir}"
    )

    print(
        f"Sheet dir     = {contact_sheet_dir}"
    )


if __name__ == "__main__":
    build_dynamic_blind_review_panels()
