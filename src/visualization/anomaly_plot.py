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