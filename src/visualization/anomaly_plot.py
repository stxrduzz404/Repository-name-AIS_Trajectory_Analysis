from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_top_anomaly_segments(
    trajectory_dir: str | Path,
    anomaly_result_path: str | Path,
    output_dir: str | Path,
    top_n: int = 6,
) -> None:
    """
    Plot the highest-ranked anomaly candidate trajectory segments.

    These plots are for model validation / interpretation.
    They are not ground-truth anomaly labels.
    """

    trajectory_dir = Path(
        trajectory_dir
    )

    anomaly_result_path = Path(
        anomaly_result_path
    )

    output_dir = Path(
        output_dir
    )

    if not trajectory_dir.exists():
        raise FileNotFoundError(
            f"Trajectory directory not found: "
            f"{trajectory_dir}"
        )

    if not anomaly_result_path.exists():
        raise FileNotFoundError(
            f"Anomaly result not found: "
            f"{anomaly_result_path}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    anomaly_df = pd.read_csv(
        anomaly_result_path
    )

    anomaly_df = (
        anomaly_df
        .sort_values(
            "ensemble_anomaly_percentile",
            ascending=False,
        )
        .head(top_n)
        .copy()
    )

    target_ids = set(
        anomaly_df[
            "segment_id"
        ].astype(str)
    )

    input_files = sorted(
        trajectory_dir.glob(
            "part-*.parquet"
        )
    )

    matched_parts = []

    columns = [
        "segment_id",
        "mmsi",
        "timestamp",
        "lat",
        "lon",
        "sog",
        "cog",
        "vessel_name",
        "vessel_type",
        "transceiver_class",
    ]

    # --------------------------------------------------
    # Read the dataset once and collect target segments
    # --------------------------------------------------

    for input_file in input_files:

        df = pd.read_parquet(
            input_file,
            columns=columns,
        )

        mask = (
            df["segment_id"]
            .astype(str)
            .isin(target_ids)
        )

        if mask.any():
            matched_parts.append(
                df.loc[
                    mask
                ].copy()
            )

        del df

    if not matched_parts:
        raise RuntimeError(
            "No target anomaly segments found."
        )

    points = pd.concat(
        matched_parts,
        ignore_index=True,
    )

    found_ids = set(
        points[
            "segment_id"
        ].astype(str)
        .unique()
    )

    missing_ids = (
        target_ids
        - found_ids
    )

    if missing_ids:
        raise RuntimeError(
            "Some anomaly segments were not found: "
            f"{sorted(missing_ids)}"
        )

    print(
        "=== TOP ANOMALY TRAJECTORY PLOTS ==="
    )

    print(
        f"Requested segments = {len(target_ids)}"
    )

    print(
        f"Found segments     = {len(found_ids)}"
    )

    print()

    # --------------------------------------------------
    # Plot one figure per trajectory
    # --------------------------------------------------

    for rank, (_, anomaly) in enumerate(
        anomaly_df.iterrows(),
        start=1,
    ):

        segment_id = str(
            anomaly["segment_id"]
        )

        segment = (
            points.loc[
                points[
                    "segment_id"
                ].astype(str)
                .eq(segment_id)
            ]
            .sort_values(
                "timestamp"
            )
            .reset_index(drop=True)
        )

        if segment.empty:
            continue

        vessel_name = (
            segment[
                "vessel_name"
            ]
            .dropna()
        )

        if not vessel_name.empty:
            vessel_name_text = str(
                vessel_name.iloc[0]
            )
        else:
            vessel_name_text = "UNKNOWN"

        vessel_type = (
            segment[
                "vessel_type"
            ]
            .dropna()
        )

        if not vessel_type.empty:
            vessel_type_text = str(
                vessel_type.iloc[0]
            )
        else:
            vessel_type_text = "UNKNOWN"

        fig, ax = plt.subplots(
            figsize=(8, 6)
        )

        ax.plot(
            segment["lon"],
            segment["lat"],
            marker=".",
            linewidth=1.2,
        )

        # Start
        ax.scatter(
            segment.iloc[0]["lon"],
            segment.iloc[0]["lat"],
            marker="o",
            s=80,
            label="Start",
        )

        # End
        ax.scatter(
            segment.iloc[-1]["lon"],
            segment.iloc[-1]["lat"],
            marker="X",
            s=90,
            label="End",
        )

        ax.annotate(
            "Start",
            (
                segment.iloc[0]["lon"],
                segment.iloc[0]["lat"],
            ),
        )

        ax.annotate(
            "End",
            (
                segment.iloc[-1]["lon"],
                segment.iloc[-1]["lat"],
            ),
        )

        title = (
            f"Anomaly Rank {rank} | "
            f"{segment_id}\n"
            f"{vessel_name_text} | "
            f"Type {vessel_type_text} | "
            f"Class {anomaly['transceiver_class']} | "
            f"Ensemble "
            f"{anomaly['ensemble_anomaly_percentile']:.4f}"
        )

        ax.set_title(
            title
        )

        ax.set_xlabel(
            "Longitude"
        )

        ax.set_ylabel(
            "Latitude"
        )

        ax.grid(
            alpha=0.3
        )

        ax.legend()

        fig.tight_layout()

        output_path = (
            output_dir
            / (
                f"rank_{rank:02d}_"
                f"{segment_id}.png"
            )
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
            f"Rank {rank:02d} | "
            f"{segment_id} | "
            f"points = {len(segment):,} | "
            f"file = {output_path.name}"
        )

    print()

    print(
        "=== ANOMALY PLOTS COMPLETE ==="
    )

    print(
        f"Plots  = {top_n}"
    )

    print(
        f"Output = {output_dir}"
    )

def build_blinded_manual_review_package(
    trajectory_dir: str | Path,
    review_set_path: str | Path,
    output_dir: str | Path,
    random_state: int = 42,
) -> None:
    """
    Build a blinded trajectory review package.

    The reviewer sees only randomized case IDs and trajectory
    geometry. Model score, review group, MMSI, vessel name,
    and vessel type are stored separately in a key file.

    This reduces confirmation bias during manual evaluation.
    """

    trajectory_dir = Path(
        trajectory_dir
    )

    review_set_path = Path(
        review_set_path
    )

    output_dir = Path(
        output_dir
    )

    plot_dir = (
        output_dir
        / "plots"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    plot_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not trajectory_dir.exists():
        raise FileNotFoundError(
            f"Trajectory directory not found: "
            f"{trajectory_dir}"
        )

    if not review_set_path.exists():
        raise FileNotFoundError(
            f"Review set not found: "
            f"{review_set_path}"
        )

    review = pd.read_csv(
        review_set_path
    )

    if len(review) != 60:
        raise RuntimeError(
            f"Expected 60 review cases, "
            f"found {len(review)}."
        )

    if review[
        "segment_id"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate segment_id in review set."
        )

    # --------------------------------------------------
    # 1. Blind / randomize review order
    # --------------------------------------------------

    blinded = (
        review
        .sample(
            frac=1.0,
            random_state=random_state,
        )
        .reset_index(drop=True)
    )

    blinded[
        "case_id"
    ] = [
        f"CASE_{i:03d}"
        for i in range(
            1,
            len(blinded) + 1,
        )
    ]

    target_ids = set(
        blinded[
            "segment_id"
        ].astype(str)
    )

    # --------------------------------------------------
    # 2. Hidden answer key
    # --------------------------------------------------

    key_columns = [
        "case_id",
        "review_group",
        "segment_id",
        "mmsi",
        "vessel_name",
        "vessel_type",
        "transceiver_class",
        "ensemble_anomaly_percentile",
    ]

    blinded[
        key_columns
    ].to_csv(
        output_dir
        / "review_key_DO_NOT_OPEN.csv",
        index=False,
    )

    # --------------------------------------------------
    # 3. Blank labeling sheet
    # --------------------------------------------------

    labels = blinded[
        [
            "case_id",
        ]
    ].copy()

    labels[
        "behavior_label"
    ] = ""

    labels[
        "data_quality_label"
    ] = ""

    labels[
        "review_notes"
    ] = ""

    labels.to_csv(
        output_dir
        / "manual_labels.csv",
        index=False,
    )

    # --------------------------------------------------
    # 4. Collect all 60 trajectories
    # --------------------------------------------------

    input_files = sorted(
        trajectory_dir.glob(
            "part-*.parquet"
        )
    )

    columns = [
        "segment_id",
        "timestamp",
        "lat",
        "lon",
    ]

    matched_parts = []

    for input_file in input_files:

        df = pd.read_parquet(
            input_file,
            columns=columns,
        )

        mask = (
            df[
                "segment_id"
            ]
            .astype(str)
            .isin(target_ids)
        )

        if mask.any():
            matched_parts.append(
                df.loc[
                    mask
                ].copy()
            )

        del df

    if not matched_parts:
        raise RuntimeError(
            "No manual-review trajectories found."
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

    if found_ids != target_ids:

        missing = (
            target_ids
            - found_ids
        )

        raise RuntimeError(
            "Missing review segments: "
            f"{sorted(missing)}"
        )

    # --------------------------------------------------
    # 5. Create blinded trajectory figures
    # --------------------------------------------------

    print(
        "=== BLINDED MANUAL REVIEW PACKAGE ==="
    )

    print(
        f"Review cases = {len(blinded)}"
    )

    print()

    for _, row in blinded.iterrows():

        case_id = row[
            "case_id"
        ]

        segment_id = str(
            row[
                "segment_id"
            ]
        )

        segment = (
            points.loc[
                points[
                    "segment_id"
                ]
                .astype(str)
                .eq(segment_id)
            ]
            .sort_values(
                "timestamp"
            )
            .reset_index(drop=True)
        )

        fig, ax = plt.subplots(
            figsize=(8, 6)
        )

        ax.plot(
            segment["lon"],
            segment["lat"],
            marker=".",
            linewidth=1.2,
        )

        ax.scatter(
            segment.iloc[0]["lon"],
            segment.iloc[0]["lat"],
            marker="o",
            s=80,
            label="Start",
        )

        ax.scatter(
            segment.iloc[-1]["lon"],
            segment.iloc[-1]["lat"],
            marker="X",
            s=90,
            label="End",
        )

        ax.set_title(
            f"{case_id} | "
            f"{len(segment):,} trajectory points"
        )

        ax.set_xlabel(
            "Longitude"
        )

        ax.set_ylabel(
            "Latitude"
        )

        ax.grid(
            alpha=0.3
        )

        ax.legend()

        fig.tight_layout()

        output_path = (
            plot_dir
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
        "=== BLINDED REVIEW PACKAGE COMPLETE ==="
    )

    print(
        f"Plots       = {len(blinded)}"
    )

    print(
        f"Label sheet = "
        f"{output_dir / 'manual_labels.csv'}"
    )

    print(
        f"Hidden key  = "
        f"{output_dir / 'review_key_DO_NOT_OPEN.csv'}"
    )

    print(
        f"Output      = {output_dir}"
    )

def build_blinded_review_contact_sheets(
    review_package_dir: str | Path,
    output_dir: str | Path,
    cases_per_sheet: int = 6,
) -> None:
    """
    Combine blinded manual-review plots into contact sheets.

    Each sheet contains multiple randomized CASE images.
    No model score, vessel identity, MMSI, or review group
    is displayed.
    """

    review_package_dir = Path(
        review_package_dir
    )

    output_dir = Path(
        output_dir
    )

    plot_dir = (
        review_package_dir
        / "plots"
    )

    if not plot_dir.exists():
        raise FileNotFoundError(
            f"Review plot directory not found: "
            f"{plot_dir}"
        )

    if cases_per_sheet <= 0:
        raise ValueError(
            "cases_per_sheet must be positive."
        )

    plot_files = sorted(
        plot_dir.glob(
            "CASE_*.png"
        )
    )

    if len(plot_files) != 60:
        raise RuntimeError(
            f"Expected 60 review plots, "
            f"found {len(plot_files)}."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    existing = list(
        output_dir.glob(
            "review_sheet_*.png"
        )
    )

    if existing:
        raise FileExistsError(
            f"Output directory already contains "
            f"{len(existing)} review sheets."
        )

    total_sheets = (
        len(plot_files)
        + cases_per_sheet
        - 1
    ) // cases_per_sheet

    print(
        "=== BLINDED REVIEW CONTACT SHEETS ==="
    )

    print(
        f"Input cases       = "
        f"{len(plot_files)}"
    )

    print(
        f"Cases per sheet   = "
        f"{cases_per_sheet}"
    )

    print(
        f"Expected sheets   = "
        f"{total_sheets}"
    )

    print()

    for sheet_number in range(
        total_sheets
    ):

        start = (
            sheet_number
            * cases_per_sheet
        )

        end = min(
            start
            + cases_per_sheet,
            len(plot_files),
        )

        sheet_files = (
            plot_files[
                start:end
            ]
        )

        rows = 2
        cols = 3

        fig, axes = plt.subplots(
            rows,
            cols,
            figsize=(18, 11),
        )

        axes = axes.flatten()

        for axis in axes:
            axis.axis(
                "off"
            )

        for axis, image_path in zip(
            axes,
            sheet_files,
        ):

            image = plt.imread(
                image_path
            )

            axis.imshow(
                image
            )

            axis.axis(
                "off"
            )

            axis.set_title(
                image_path.stem,
                fontsize=12,
                fontweight="bold",
            )

        fig.suptitle(
            (
                f"Blinded Manual Review "
                f"Sheet {sheet_number + 1:02d}"
            ),
            fontsize=16,
        )

        fig.tight_layout(
            rect=[
                0,
                0,
                1,
                0.97,
            ]
        )

        output_path = (
            output_dir
            / (
                f"review_sheet_"
                f"{sheet_number + 1:02d}.png"
            )
        )

        fig.savefig(
            output_path,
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
            f"cases = {len(sheet_files)} | "
            f"file = {output_path.name}"
        )

    output_files = sorted(
        output_dir.glob(
            "review_sheet_*.png"
        )
    )

    if len(output_files) != total_sheets:
        raise RuntimeError(
            "Contact-sheet count mismatch."
        )

    print()

    print(
        "=== REVIEW CONTACT SHEETS COMPLETE ==="
    )

    print(
        f"Input cases   = {len(plot_files)}"
    )

    print(
        f"Output sheets = {len(output_files)}"
    )

    print(
        f"Output        = {output_dir}"
    )