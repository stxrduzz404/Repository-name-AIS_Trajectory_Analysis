from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    ROOT
    / "data"
    / "processed"
    / "noaa"
    / "2018"
    / "sensitivity"
)

TABLE_DIR = (
    ROOT
    / "reports"
    / "tables"
)

FILES = {
    35: DATA_DIR / "anomaly_detection_dynamic_v3_k35.csv",
    100: DATA_DIR / "anomaly_detection_dynamic_v3_k100.csv",
    200: DATA_DIR / "anomaly_detection_dynamic_v3_k200.csv",
}


def load_result(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        usecols=[
            "segment_id",
            "ensemble_anomaly_percentile",
        ],
    )

    if df["segment_id"].duplicated().any():
        raise RuntimeError(
            f"Duplicate segment_id: {path}"
        )

    return df.set_index("segment_id")


def top_ids(
    df: pd.DataFrame,
    n: int,
) -> set[str]:
    return set(
        df
        .sort_values(
            "ensemble_anomaly_percentile",
            ascending=False,
        )
        .head(n)
        .index
    )


def main() -> None:
    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {
        k: load_result(path)
        for k, path in FILES.items()
    }

    comparisons = [
        (35, 100),
        (100, 200),
        (35, 200),
    ]

    rows = []

    for k1, k2 in comparisons:
        joined = results[k1].join(
            results[k2],
            how="inner",
            lsuffix=f"_k{k1}",
            rsuffix=f"_k{k2}",
        )

        col1 = (
            f"ensemble_anomaly_percentile_k{k1}"
        )

        col2 = (
            f"ensemble_anomaly_percentile_k{k2}"
        )

        spearman = joined[
            [col1, col2]
        ].corr(
            method="spearman"
        ).iloc[0, 1]

        top20_1 = top_ids(
            results[k1],
            20,
        )

        top20_2 = top_ids(
            results[k2],
            20,
        )

        top100_1 = top_ids(
            results[k1],
            100,
        )

        top100_2 = top_ids(
            results[k2],
            100,
        )

        rows.append(
            {
                "comparison": (
                    f"k={k1} vs k={k2}"
                ),
                "segments": len(joined),
                "spearman": spearman,
                "top20_overlap": len(
                    top20_1 & top20_2
                ),
                "top20_total": 20,
                "top100_overlap": len(
                    top100_1 & top100_2
                ),
                "top100_total": 100,
            }
        )

    output = pd.DataFrame(rows)

    output_path = (
        TABLE_DIR
        / "final_v3_lof_sensitivity.csv"
    )

    output.to_csv(
        output_path,
        index=False,
    )

    print(
        "=== FINAL V3 LOF SENSITIVITY ==="
    )

    print(
        output.to_string(
            index=False,
        )
    )

    print()
    print(
        f"Output = {output_path}"
    )


if __name__ == "__main__":
    main()