from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


REQUIRED_PLOT_COLUMNS = {
    "timestamp",
    "mmsi",
    "lat",
    "lon",
}


def plot_single_vessel_trajectory(
    df: pd.DataFrame,
    output_path: str | Path,
    vessel_name: str | None = None,
    title: str | None = None,
    dpi: int = 200,
) -> Path:
    """
    Plot and save a single-vessel AIS trajectory.

    Parameters
    ----------
    df:
        AIS DataFrame using the project standard schema.

    output_path:
        Path of the output figure.

    vessel_name:
        Optional vessel name shown in the plot title.
        If not provided, the function tries to read it
        from the vessel_name column.

    title:
        Optional custom plot title.

    dpi:
        Output image resolution.

    Returns
    -------
    Path
        Saved figure path.
    """

    # --------------------------------------------------
    # 1. Check required columns
    # --------------------------------------------------

    missing_columns = (
        REQUIRED_PLOT_COLUMNS
        - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            "AIS data is missing plotting columns: "
            f"{sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError(
            "Cannot plot an empty AIS DataFrame."
        )

    # --------------------------------------------------
    # 2. Make sure this is a single-vessel trajectory
    # --------------------------------------------------

    unique_mmsi = (
        df["mmsi"]
        .dropna()
        .unique()
    )

    if len(unique_mmsi) != 1:
        raise ValueError(
            "plot_single_vessel_trajectory() requires "
            "exactly one MMSI."
        )

    mmsi = int(unique_mmsi[0])

    # --------------------------------------------------
    # 3. Prepare trajectory
    # --------------------------------------------------

    plot_df = (
        df
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------
    # 4. Determine vessel name
    # --------------------------------------------------

    if vessel_name is None and "vessel_name" in plot_df.columns:
        names = (
            plot_df["vessel_name"]
            .dropna()
            .astype(str)
            .str.strip()
        )

        names = names[names != ""]

        if not names.empty:
            vessel_name = names.iloc[0]

    if not vessel_name:
        vessel_name = "Unknown Vessel"

    # --------------------------------------------------
    # 5. Determine plot title
    # --------------------------------------------------

    if title is None:
        start_time = plot_df["timestamp"].min()

        if pd.notna(start_time):
            date_text = start_time.strftime("%Y-%m-%d")
        else:
            date_text = "Unknown Date"

        title = (
            f"{vessel_name} (MMSI {mmsi})\n"
            f"AIS Trajectory - {date_text}"
        )

    # --------------------------------------------------
    # 6. Create figure
    # --------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    # Trajectory line
    ax.plot(
        plot_df["lon"],
        plot_df["lat"],
        linewidth=1.5,
        label="Trajectory",
    )

    # Start point
    ax.scatter(
        plot_df.iloc[0]["lon"],
        plot_df.iloc[0]["lat"],
        s=80,
        marker="o",
        label="Start",
        zorder=3,
    )

    # End point
    ax.scatter(
        plot_df.iloc[-1]["lon"],
        plot_df.iloc[-1]["lat"],
        s=80,
        marker="X",
        label="End",
        zorder=3,
    )

    ax.set_title(title)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    # --------------------------------------------------
    # 7. Save figure
    # --------------------------------------------------

    fig.savefig(
        output_path,
        dpi=dpi,
    )

    plt.close(fig)

    return output_path