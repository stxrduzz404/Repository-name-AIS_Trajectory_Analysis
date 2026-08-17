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
BEHAVIOR_MODEL_FEATURES = [
    "straightness_ratio",
    "median_sog_knots",
    "p95_sog_knots",
    "median_course_change_deg",
    "p95_course_change_deg",
    "median_segment_distance_km",
    "p95_segment_distance_km",
    "median_implied_speed_knots",
    "p95_implied_speed_knots",
    "zero_distance_ratio",
]


BEHAVIOR_LOG1P_FEATURES = {
    "median_sog_knots",
    "p95_sog_knots",
    "median_segment_distance_km",
    "p95_segment_distance_km",
    "median_implied_speed_knots",
    "p95_implied_speed_knots",
}


def _prepare_behavior_matrix(
    df: pd.DataFrame,
) -> np.ndarray:
    """
    Prepare movement-behavior features for anomaly detection.
    """

    missing_columns = (
        set(BEHAVIOR_MODEL_FEATURES)
        - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing behavior features: "
            f"{sorted(missing_columns)}"
        )

    X = df[
        BEHAVIOR_MODEL_FEATURES
    ].copy()

    for column in BEHAVIOR_MODEL_FEATURES:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce",
        )

    for column in BEHAVIOR_LOG1P_FEATURES:

        X.loc[
            X[column] < 0,
            column,
        ] = np.nan

        X[column] = np.log1p(
            X[column]
        )

    imputer = SimpleImputer(
        strategy="median",
    )

    X = imputer.fit_transform(
        X
    )

    scaler = RobustScaler()

    X = scaler.fit_transform(
        X
    )

    if not np.isfinite(
        X
    ).all():
        raise RuntimeError(
            "Behavior model matrix contains "
            "invalid values."
        )

    return X


def _vessel_type_group(
    vessel_type,
) -> str:
    """
    Convert AIS vessel type to a broad operational group.
    """

    if pd.isna(vessel_type):
        return "UNKNOWN"

    try:
        code = int(
            float(vessel_type)
        )
    except (TypeError, ValueError):
        return "UNKNOWN"

    if 30 <= code <= 35:
        return "SPECIAL"

    if 36 <= code <= 37:
        return "RECREATIONAL"

    if 40 <= code <= 49:
        return "HSC"

    if 50 <= code <= 59:
        return "SERVICE"

    if 60 <= code <= 69:
        return "PASSENGER"

    if 70 <= code <= 79:
        return "CARGO"

    if 80 <= code <= 89:
        return "TANKER"

    if 90 <= code <= 99:
        return "OTHER"

    return "UNKNOWN"


def _fit_behavior_group(
    df: pd.DataFrame,
    random_state: int,
    lof_neighbors: int,
) -> pd.DataFrame:
    """
    Fit Isolation Forest and LOF to one behavior group.
    """

    result = df.copy()

    X = _prepare_behavior_matrix(
        result
    )

    isolation_forest = IsolationForest(
        n_estimators=500,
        max_samples="auto",
        contamination="auto",
        random_state=random_state,
        n_jobs=-1,
    )

    isolation_forest.fit(
        X
    )

    result[
        "_if_score"
    ] = -isolation_forest.score_samples(
        X
    )

    actual_neighbors = min(
        lof_neighbors,
        len(result) - 1,
    )

    lof = LocalOutlierFactor(
        n_neighbors=actual_neighbors,
        contamination="auto",
        n_jobs=-1,
    )

    lof.fit_predict(
        X
    )

    result[
        "_lof_score"
    ] = -lof.negative_outlier_factor_

    result[
        "_if_percentile"
    ] = (
        result[
            "_if_score"
        ]
        .rank(
            method="average",
            pct=True,
        )
    )

    result[
        "_lof_percentile"
    ] = (
        result[
            "_lof_score"
        ]
        .rank(
            method="average",
            pct=True,
        )
    )

    return result


def run_behavior_anomaly_detection_v2(
    feature_path: str | Path,
    trajectory_dir: str | Path,
    output_path: str | Path,
    summary_path: str | Path,
    min_type_group_size: int = 100,
    random_state: int = 42,
    lof_neighbors: int = 35,
) -> pd.DataFrame:
    """
    Behavior-focused anomaly baseline v2.

    Differences from v1
    -------------------
    - Removes sampling / data-quality variables from model input.
    - Uses only movement and trajectory-shape features.
    - Adds vessel-type context.
    - Large vessel-type groups are modeled independently.
    - Small groups fall back to Class A / Class B models.

    The output remains an anomaly ranking, not a ground-truth label.
    """

    feature_path = Path(
        feature_path
    )

    trajectory_dir = Path(
        trajectory_dir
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

    if not trajectory_dir.exists():
        raise FileNotFoundError(
            f"Trajectory directory not found: "
            f"{trajectory_dir}"
        )

    df = pd.read_csv(
        feature_path
    )

    if df[
        "segment_id"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate segment_id in feature table."
        )

    # --------------------------------------------------
    # 1. Load vessel metadata
    # --------------------------------------------------

    metadata_parts = []

    trajectory_files = sorted(
        trajectory_dir.glob(
            "part-*.parquet"
        )
    )

    for trajectory_file in trajectory_files:

        metadata = pd.read_parquet(
            trajectory_file,
            columns=[
                "segment_id",
                "vessel_name",
                "vessel_type",
            ],
        )

        metadata = (
            metadata
            .drop_duplicates(
                subset=[
                    "segment_id",
                ]
            )
        )

        metadata_parts.append(
            metadata
        )

    metadata = pd.concat(
        metadata_parts,
        ignore_index=True,
    )

    metadata = (
        metadata
        .drop_duplicates(
            subset=[
                "segment_id",
            ]
        )
    )

    df = df.merge(
        metadata,
        on="segment_id",
        how="left",
        validate="one_to_one",
    )

    if len(df) != 13035:
        raise RuntimeError(
            "Unexpected segment count "
            "after metadata merge."
        )

    df[
        "vessel_type_group"
    ] = (
        df[
            "vessel_type"
        ]
        .apply(
            _vessel_type_group
        )
    )

    df[
        "behavior_group"
    ] = (
        df[
            "transceiver_class"
        ].astype(str)
        + "_"
        + df[
            "vessel_type_group"
        ]
    )

    # --------------------------------------------------
    # 2. Initialize output columns
    # --------------------------------------------------

    df[
        "behavior_iforest_anomaly_score"
    ] = np.nan

    df[
        "behavior_lof_anomaly_score"
    ] = np.nan

    df[
        "behavior_iforest_percentile"
    ] = np.nan

    df[
        "behavior_lof_percentile"
    ] = np.nan

    df[
        "behavior_model_scope"
    ] = ""

    # --------------------------------------------------
    # 3. Class fallback models
    # --------------------------------------------------

    for vessel_class in [
        "A",
        "B",
    ]:

        mask = (
            df[
                "transceiver_class"
            ]
            .eq(vessel_class)
        )

        class_df = (
            df.loc[
                mask
            ]
            .copy()
        )

        scored = _fit_behavior_group(
            class_df,
            random_state,
            lof_neighbors,
        )

        df.loc[
            scored.index,
            "behavior_iforest_anomaly_score",
        ] = scored[
            "_if_score"
        ]

        df.loc[
            scored.index,
            "behavior_lof_anomaly_score",
        ] = scored[
            "_lof_score"
        ]

        df.loc[
            scored.index,
            "behavior_iforest_percentile",
        ] = scored[
            "_if_percentile"
        ]

        df.loc[
            scored.index,
            "behavior_lof_percentile",
        ] = scored[
            "_lof_percentile"
        ]

        df.loc[
            scored.index,
            "behavior_model_scope",
        ] = (
            f"CLASS_{vessel_class}"
        )

    # --------------------------------------------------
    # 4. Vessel-type contextual models
    # --------------------------------------------------

    group_counts = (
        df[
            "behavior_group"
        ]
        .value_counts()
    )

    contextual_groups = {}

    for group_name, group_size in (
        group_counts.items()
    ):

        if (
            group_size
            < min_type_group_size
        ):
            continue

        mask = (
            df[
                "behavior_group"
            ]
            .eq(group_name)
        )

        group_df = (
            df.loc[
                mask
            ]
            .copy()
        )

        scored = _fit_behavior_group(
            group_df,
            random_state,
            lof_neighbors,
        )

        df.loc[
            scored.index,
            "behavior_iforest_anomaly_score",
        ] = scored[
            "_if_score"
        ]

        df.loc[
            scored.index,
            "behavior_lof_anomaly_score",
        ] = scored[
            "_lof_score"
        ]

        df.loc[
            scored.index,
            "behavior_iforest_percentile",
        ] = scored[
            "_if_percentile"
        ]

        df.loc[
            scored.index,
            "behavior_lof_percentile",
        ] = scored[
            "_lof_percentile"
        ]

        df.loc[
            scored.index,
            "behavior_model_scope",
        ] = (
            "TYPE_"
            + group_name
        )

        contextual_groups[
            group_name
        ] = int(
            group_size
        )

    # --------------------------------------------------
    # 5. Ensemble score
    # --------------------------------------------------

    df[
        "ensemble_anomaly_percentile"
    ] = (
        (
            df[
                "behavior_iforest_percentile"
            ]
            + df[
                "behavior_lof_percentile"
            ]
        )
        / 2.0
    )

    df[
        "top_5pct_anomaly_review"
    ] = (
        df[
            "ensemble_anomaly_percentile"
        ]
        >= 0.95
    )

    df[
        "top_1pct_anomaly_review"
    ] = (
        df[
            "ensemble_anomaly_percentile"
        ]
        >= 0.99
    )

    df[
        "iforest_lof_agree_top5"
    ] = (
        (
            df[
                "behavior_iforest_percentile"
            ]
            >= 0.95
        )
        &
        (
            df[
                "behavior_lof_percentile"
            ]
            >= 0.95
        )
    )

    # --------------------------------------------------
    # 6. Integrity
    # --------------------------------------------------

    score_columns = [
        "behavior_iforest_anomaly_score",
        "behavior_lof_anomaly_score",
        "behavior_iforest_percentile",
        "behavior_lof_percentile",
        "ensemble_anomaly_percentile",
    ]

    if not np.isfinite(
        df[
            score_columns
        ].to_numpy(
            dtype=float
        )
    ).all():
        raise RuntimeError(
            "Invalid Behavior v2 scores."
        )

    # --------------------------------------------------
    # 7. Sort and save
    # --------------------------------------------------

    df = (
        df
        .sort_values(
            "ensemble_anomaly_percentile",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        output_path,
        index=False,
    )

    summary = {
        "input_segments": len(df),
        "model_features": (
            BEHAVIOR_MODEL_FEATURES
        ),
        "model_feature_count": len(
            BEHAVIOR_MODEL_FEATURES
        ),
        "minimum_context_group_size": (
            min_type_group_size
        ),
        "contextual_groups": (
            contextual_groups
        ),
        "top_5pct_review": int(
            df[
                "top_5pct_anomaly_review"
            ].sum()
        ),
        "top_1pct_review": int(
            df[
                "top_1pct_anomaly_review"
            ].sum()
        ),
        "iforest_lof_agree_top5": int(
            df[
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

    print(
        "=== BEHAVIOR ANOMALY BASELINE V2 COMPLETE ==="
    )

    print(
        f"Input segments          = "
        f"{len(df):,}"
    )

    print(
        f"Behavior features       = "
        f"{len(BEHAVIOR_MODEL_FEATURES):,}"
    )

    print(
        f"Contextual groups       = "
        f"{len(contextual_groups):,}"
    )

    print(
        f"Class fallback segments = "
        f"{int(df['behavior_model_scope'].str.startswith('CLASS_').sum()):,}"
    )

    print(
        f"Type-context segments   = "
        f"{int(df['behavior_model_scope'].str.startswith('TYPE_').sum()):,}"
    )

    print(
        f"Top 5% review           = "
        f"{int(df['top_5pct_anomaly_review'].sum()):,}"
    )

    print(
        f"Top 1% review           = "
        f"{int(df['top_1pct_anomaly_review'].sum()):,}"
    )

    print(
        f"IF + LOF agree top 5%   = "
        f"{int(df['iforest_lof_agree_top5'].sum()):,}"
    )

    print(
        f"Output                  = "
        f"{output_path}"
    )

    print(
        f"Summary                 = "
        f"{summary_path}"
    )

    return df
