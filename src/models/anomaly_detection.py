from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler


# --------------------------------------------------
# Model feature configuration
# --------------------------------------------------

MODEL_FEATURES = [
    "segment_point_count",
    "segment_duration_minutes",
    "total_distance_km",
    "displacement_km",
    "straightness_ratio",
    "median_sog_knots",
    "p95_sog_knots",
    "valid_sog_ratio",
    "valid_cog_ratio",
    "median_course_change_deg",
    "p95_course_change_deg",
    "median_time_gap_s",
    "p95_time_gap_s",
    "median_segment_distance_km",
    "p95_segment_distance_km",
    "median_implied_speed_knots",
    "p95_implied_speed_knots",
    "zero_distance_ratio",
]


# Highly right-skewed non-negative features.
# log1p reduces domination by extreme numerical tails.
LOG1P_FEATURES = {
    "segment_point_count",
    "segment_duration_minutes",
    "total_distance_km",
    "displacement_km",
    "median_time_gap_s",
    "p95_time_gap_s",
    "median_segment_distance_km",
    "p95_segment_distance_km",
    "median_implied_speed_knots",
    "p95_implied_speed_knots",
}


def _prepare_model_matrix(
    df: pd.DataFrame,
) -> tuple[np.ndarray, SimpleImputer, RobustScaler]:
    """
    Prepare anomaly-detection feature matrix.

    Steps:
    - select model features
    - log1p selected skewed variables
    - median imputation
    - robust scaling
    """

    missing_columns = (
        set(MODEL_FEATURES)
        - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing model feature columns: "
            f"{sorted(missing_columns)}"
        )

    X = df[
        MODEL_FEATURES
    ].copy()

    for column in LOG1P_FEATURES:
        if column in X.columns:
            X[column] = pd.to_numeric(
                X[column],
                errors="coerce",
            )

            # These variables should be non-negative.
            # Negative values are treated as missing.
            X.loc[
                X[column] < 0,
                column,
            ] = np.nan

            X[column] = np.log1p(
                X[column]
            )

    # All remaining model features -> numeric
    for column in MODEL_FEATURES:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce",
        )

    imputer = SimpleImputer(
        strategy="median",
    )

    X_imputed = imputer.fit_transform(
        X
    )

    scaler = RobustScaler()

    X_scaled = scaler.fit_transform(
        X_imputed
    )

    if not np.isfinite(
        X_scaled
    ).all():
        raise RuntimeError(
            "Prepared model matrix contains "
            "NaN or infinite values."
        )

    return (
        X_scaled,
        imputer,
        scaler,
    )


def run_anomaly_detection_baseline_v1(
    feature_path: str | Path,
    output_path: str | Path,
    summary_path: str | Path,
    random_state: int = 42,
    lof_neighbors: int = 35,
) -> pd.DataFrame:
    """
    Run unsupervised anomaly-detection baseline.

    Models
    ------
    1. Isolation Forest
    2. Local Outlier Factor

    Important:
    Class A and Class B are modeled separately because
    their AIS reporting behavior differs.

    No fixed contamination rate is used as the research
    definition of anomaly. Instead, models produce scores
    and segments are ranked within their transceiver class.
    """

    feature_path = Path(
        feature_path
    )

    output_path = Path(
        output_path
    )

    summary_path = Path(
        summary_path
    )

    if not feature_path.exists():
        raise FileNotFoundError(
            f"Feature file not found: "
            f"{feature_path}"
        )

    df = pd.read_csv(
        feature_path
    )

    required_columns = {
        "segment_id",
        "mmsi",
        "transceiver_class",
    }

    missing_columns = (
        required_columns
        - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing identifier columns: "
            f"{sorted(missing_columns)}"
        )

    if df[
        "segment_id"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate segment_id detected."
        )

    result_parts = []

    class_summaries = {}

    print(
        "=== ANOMALY DETECTION BASELINE V1 ==="
    )

    print(
        f"Input segments = {len(df):,}"
    )

    print(
        f"Model features = "
        f"{len(MODEL_FEATURES):,}"
    )

    print()

    # --------------------------------------------------
    # Model Class A / Class B separately
    # --------------------------------------------------

    for vessel_class in [
        "A",
        "B",
    ]:
        class_df = (
            df.loc[
                df[
                    "transceiver_class"
                ].eq(vessel_class)
            ]
            .copy()
            .reset_index(drop=True)
        )

        if len(class_df) < 10:
            raise RuntimeError(
                f"Not enough Class "
                f"{vessel_class} segments."
            )

        X, _, _ = (
            _prepare_model_matrix(
                class_df
            )
        )

        # ----------------------------------------------
        # Isolation Forest
        # ----------------------------------------------

        isolation_forest = (
            IsolationForest(
                n_estimators=500,
                max_samples="auto",
                contamination="auto",
                random_state=random_state,
                n_jobs=-1,
            )
        )

        isolation_forest.fit(
            X
        )

        # sklearn: lower score = more abnormal.
        # Negate it so larger value means more abnormal.
        class_df[
            "iforest_anomaly_score"
        ] = -isolation_forest.score_samples(
            X
        )

        # ----------------------------------------------
        # Local Outlier Factor
        # ----------------------------------------------

        actual_neighbors = min(
            lof_neighbors,
            len(class_df) - 1,
        )

        lof = LocalOutlierFactor(
            n_neighbors=actual_neighbors,
            contamination="auto",
            n_jobs=-1,
        )

        lof.fit_predict(
            X
        )

        # sklearn negative_outlier_factor_:
        # lower/more negative = more abnormal.
        class_df[
            "lof_anomaly_score"
        ] = -lof.negative_outlier_factor_

        # ----------------------------------------------
        # Within-class percentile ranking
        # ----------------------------------------------

        class_df[
            "iforest_anomaly_percentile"
        ] = (
            class_df[
                "iforest_anomaly_score"
            ]
            .rank(
                method="average",
                pct=True,
            )
        )

        class_df[
            "lof_anomaly_percentile"
        ] = (
            class_df[
                "lof_anomaly_score"
            ]
            .rank(
                method="average",
                pct=True,
            )
        )

        class_df[
            "ensemble_anomaly_percentile"
        ] = (
            (
                class_df[
                    "iforest_anomaly_percentile"
                ]
                + class_df[
                    "lof_anomaly_percentile"
                ]
            )
            / 2.0
        )

        # Research review flags, not ground-truth labels.
        class_df[
            "top_5pct_anomaly_review"
        ] = (
            class_df[
                "ensemble_anomaly_percentile"
            ]
            >= 0.95
        )

        class_df[
            "top_1pct_anomaly_review"
        ] = (
            class_df[
                "ensemble_anomaly_percentile"
            ]
            >= 0.99
        )

        class_df[
            "iforest_lof_agree_top5"
        ] = (
            (
                class_df[
                    "iforest_anomaly_percentile"
                ]
                >= 0.95
            )
            & (
                class_df[
                    "lof_anomaly_percentile"
                ]
                >= 0.95
            )
        )

        class_summaries[
            vessel_class
        ] = {
            "segments": len(
                class_df
            ),
            "lof_neighbors": (
                actual_neighbors
            ),
            "top_5pct_review": int(
                class_df[
                    "top_5pct_anomaly_review"
                ].sum()
            ),
            "top_1pct_review": int(
                class_df[
                    "top_1pct_anomaly_review"
                ].sum()
            ),
            "iforest_lof_agree_top5": int(
                class_df[
                    "iforest_lof_agree_top5"
                ].sum()
            ),
        }

        print(
            f"Class {vessel_class} | "
            f"segments = {len(class_df):,} | "
            f"LOF neighbors = "
            f"{actual_neighbors:,} | "
            f"top 1% review = "
            f"{int(class_df['top_1pct_anomaly_review'].sum()):,}"
        )

        result_parts.append(
            class_df
        )

    # --------------------------------------------------
    # Combine
    # --------------------------------------------------

    result = pd.concat(
        result_parts,
        ignore_index=True,
    )

    result = (
        result
        .sort_values(
            "ensemble_anomaly_percentile",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    # --------------------------------------------------
    # Integrity
    # --------------------------------------------------

    if len(result) != len(df):
        raise RuntimeError(
            "Model output segment count "
            "does not match input."
        )

    if result[
        "segment_id"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate segment_id in model output."
        )

    score_columns = [
        "iforest_anomaly_score",
        "lof_anomaly_score",
        "iforest_anomaly_percentile",
        "lof_anomaly_percentile",
        "ensemble_anomaly_percentile",
    ]

    if not np.isfinite(
        result[
            score_columns
        ].to_numpy(
            dtype=float
        )
    ).all():
        raise RuntimeError(
            "Invalid anomaly score detected."
        )

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        output_path,
        index=False,
    )

    summary = {
        "input_segments": len(df),
        "output_segments": len(result),
        "model_features": MODEL_FEATURES,
        "random_state": random_state,
        "classes": class_summaries,
        "total_top_5pct_review": int(
            result[
                "top_5pct_anomaly_review"
            ].sum()
        ),
        "total_top_1pct_review": int(
            result[
                "top_1pct_anomaly_review"
            ].sum()
        ),
        "total_iforest_lof_agree_top5": int(
            result[
                "iforest_lof_agree_top5"
            ].sum()
        ),
    }

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print()

    print(
        "=== ANOMALY DETECTION BASELINE V1 COMPLETE ==="
    )

    print(
        f"Input segments          = "
        f"{len(df):,}"
    )

    print(
        f"Output segments         = "
        f"{len(result):,}"
    )

    print(
        f"Model features          = "
        f"{len(MODEL_FEATURES):,}"
    )

    print(
        f"Top 5% review           = "
        f"{int(result['top_5pct_anomaly_review'].sum()):,}"
    )

    print(
        f"Top 1% review           = "
        f"{int(result['top_1pct_anomaly_review'].sum()):,}"
    )

    print(
        f"IF + LOF agree top 5%   = "
        f"{int(result['iforest_lof_agree_top5'].sum()):,}"
    )

    print(
        f"Output                  = "
        f"{output_path}"
    )

    print(
        f"Summary                 = "
        f"{summary_path}"
    )

    return result