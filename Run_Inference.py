# =============================================================================
# run_inference.py
# PURPOSE : Single entry point for all user-facing analysis tasks.
#           The user uploads a CSV and specifies what kind of analysis they want.
#
#           THREE MODES
#           -----------
#           1. predict    — use trained models to predict one or more target columns
#           2. segment    — cluster orders into groups using KMeans
#           3. anomaly    — flag unusual orders using IsolationForest
#
#           USAGE EXAMPLES
#           --------------
#           # Predict all registered targets
#           python run_inference.py data.csv --mode predict
#
#           # Predict specific targets only
#           python run_inference.py data.csv --mode predict --targets payment_value review_score
#
#           # Segment orders into 4 groups based on payment and delivery
#           python run_inference.py data.csv --mode segment --segment_on payment_value delivery_days --k 4
#
#           # Flag top 5% most anomalous orders across all numeric columns
#           python run_inference.py data.csv --mode anomaly --contamination 0.05
#
#           # Flag anomalies on specific columns only
#           python run_inference.py data.csv --mode anomaly --anomaly_on payment_value delivery_days --contamination 0.03
# =============================================================================

import sys
import os
import argparse
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster      import KMeans
from sklearn.ensemble     import IsolationForest
from sklearn.impute       import SimpleImputer


OUTPUT_DIR = "Datas/predictions"


# ===========================================================================
# ARGUMENT PARSING
# ===========================================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Run prediction, segmentation, or anomaly detection on a CSV file."
    )

    parser.add_argument(
        "csv_path",
        type=str,
        help="Path to the input CSV file"
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["predict", "segment", "anomaly"],
        default="predict",
        help="Analysis mode: predict | segment | anomaly  (default: predict)"
    )

    # ---- PREDICT options ----
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["all"],
        help="For predict mode: which columns to predict. "
             "Use 'all' to predict every registered target. "
             "Example: --targets payment_value review_score"
    )

    # ---- SEGMENT options ----
    parser.add_argument(
        "--segment_on",
        nargs="+",
        default=None,
        help="For segment mode: which columns to cluster on. "
             "Example: --segment_on payment_value delivery_days avg_freight"
    )

    parser.add_argument(
        "--k",
        type=int,
        default=4,
        help="For segment mode: number of clusters (default: 4)"
    )

    # ---- ANOMALY options ----
    parser.add_argument(
        "--anomaly_on",
        nargs="+",
        default=None,
        help="For anomaly mode: which columns to watch. "
             "Defaults to all numeric columns if not specified."
    )

    parser.add_argument(
        "--contamination",
        type=float,
        default=0.05,
        help="For anomaly mode: expected fraction of anomalies (default: 0.05 = 5%%)"
    )

    return parser.parse_args()


# ===========================================================================
# SHARED PREP: clean and engineer features (same as training)
# ===========================================================================

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply cleaning and feature engineering so the data matches what the
    trained models expect.  Mirrors Inference_Pipeline._clean() and
    _engineer_features() exactly.
    """

    # Fill missing values
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in ["int64", "float64"]:
                df[col] = df[col].fillna(df[col].mean())
            else:
                mode = df[col].mode()
                df[col] = df[col].fillna(mode[0] if not mode.empty else "Unknown")

    # Cap outliers with IQR
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    id_cols  = [c for c in df.columns if df[c].nunique() == len(df)]
    for col in num_cols:
        if col in id_cols:
            continue
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        df[col] = df[col].clip(lower=Q1 - 1.5 * IQR, upper=Q3 + 1.5 * IQR)

    # Log transform + quantile bins for numeric columns
    for col in [c for c in num_cols if c not in id_cols]:
        df[f"{col}_log"] = np.log1p(df[col].clip(lower=0))
        df[f"{col}_bin"] = pd.qcut(df[col], q=5, duplicates="drop", labels=False).astype("Int64")

    # Frequency encoding for categorical columns
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in [c for c in cat_cols if c not in id_cols]:
        freq = df[col].value_counts()
        df[f"{col}_freq"] = df[col].map(freq).fillna(0).astype(int)

    # Interaction terms
    eligible = [c for c in num_cols if c not in id_cols]
    if len(eligible) >= 2:
        df[f"{eligible[0]}_x_{eligible[1]}"] = df[eligible[0]] * df[eligible[1]]
    if len(eligible) >= 3:
        df[f"{eligible[1]}_x_{eligible[2]}"] = df[eligible[1]] * df[eligible[2]]

    return df


# ===========================================================================
# MODE 1: PREDICTION
# ===========================================================================

def run_predict(df: pd.DataFrame, targets: list) -> pd.DataFrame:
    """
    Load saved .pkl models and predict the requested target columns.
    If targets == ['all'], predict every target in the registry.
    """

    import json, joblib
    from sklearn.impute import SimpleImputer

    REGISTRY_PATH = "models/model_registry.json"

    if not os.path.exists(REGISTRY_PATH):
        print(" No model registry found. Run run_pipeline.py and build_registry.py first.")
        return df

    with open(REGISTRY_PATH) as f:
        registry = json.load(f)

    # Filter registry to only the requested targets
    if targets == ["all"]:
        active_targets = registry
    else:
        active_targets = {t: registry[t] for t in targets if t in registry}
        missing = [t for t in targets if t not in registry]
        if missing:
            print(f" Warning: these targets are not in the registry: {missing}")

    print(f"\n Predicting {len(active_targets)} target(s): {list(active_targets.keys())}")

    featured_df = prepare_features(df.copy())
    results_df  = df.copy()   # output keeps original columns

    for target, meta in active_targets.items():

        model_path = meta["model_path"]

        if not os.path.exists(model_path):
            print(f"  Skipping '{target}' — .pkl not found at {model_path}")
            continue

        print(f"  Predicting: {target}  [{meta['model_name']}, {meta['problem']}]")

        try:
            model = joblib.load(model_path)

            X = featured_df.copy()
            if target in X.columns:
                X = X.drop(columns=[target])

            # Drop IDs and high-cardinality text
            id_cols = [c for c in X.columns if X[c].nunique() == len(X)]
            X = X.drop(columns=id_cols, errors="ignore")
            high_card = [c for c in X.select_dtypes(include=["object"]).columns if X[c].nunique() > 50]
            X = X.drop(columns=high_card, errors="ignore")

            # Drop leakage columns
            leakage = [c for c in X.columns if c.startswith(target+"_") or ("_x_" in c and target in c.split("_x_"))]
            X = X.drop(columns=leakage, errors="ignore")

            # Encode + impute
            X = pd.get_dummies(X, drop_first=True)
            all_nan = [c for c in X.columns if X[c].isna().all()]
            X = X.drop(columns=all_nan)
            surviving = X.columns.tolist()
            imputer = SimpleImputer(strategy="median")
            X = pd.DataFrame(imputer.fit_transform(X), columns=surviving, index=X.index)

            # Align columns to model expectations
            if hasattr(model, "feature_names_in_"):
                for col in model.feature_names_in_:
                    if col not in X.columns:
                        X[col] = 0
                X = X[list(model.feature_names_in_)]

            raw_predictions = model.predict(X)

            # Decode integer predictions back to original labels if a
            # LabelEncoder was saved during training.
            # Without this, classification outputs are 0,1,2 instead of
            # "delivered", score 4, etc.
            encoder_path = meta.get("encoder_path")
            if encoder_path and os.path.exists(encoder_path):
                import joblib as _jl
                encoder = _jl.load(encoder_path)
                raw_predictions = encoder.inverse_transform(raw_predictions.astype(int))
                print(f"   Decoded labels: {list(encoder.classes_)}")

            results_df[f"predicted_{target}"] = raw_predictions
            print(f"   Done")

        except Exception as e:
            print(f"   Failed: {e}")

    return results_df


# ===========================================================================
# MODE 2: SEGMENTATION
# ===========================================================================

def run_segment(df: pd.DataFrame, segment_on: list, k: int) -> pd.DataFrame:
    """
    Cluster rows into k groups using KMeans.
    If segment_on is None, uses all numeric columns.

    Output adds:
      segment          — integer cluster label (0 to k-1)
      segment_label    — human-readable label built from cluster means
                         e.g. "High payment / Fast delivery / Low freight"
    """

    print(f"\n Segmentation: k={k} clusters")

    num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    id_cols  = [c for c in df.columns if df[c].nunique() == len(df)]
    eligible = [c for c in num_cols if c not in id_cols]

    # Use user-specified columns or fall back to all eligible numeric columns
    cols_to_use = segment_on if segment_on else eligible
    cols_to_use = [c for c in cols_to_use if c in df.columns]

    if not cols_to_use:
        print(" No valid columns found for segmentation.")
        return df

    print(f" Clustering on: {cols_to_use}")

    X = df[cols_to_use].copy()

    # Fill NaN and scale
    imputer = SimpleImputer(strategy="median")
    scaler  = StandardScaler()
    X_clean  = imputer.fit_transform(X)
    X_scaled = scaler.fit_transform(X_clean)

    # Fit KMeans
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    df = df.copy()
    df["segment"] = labels

    # Build human-readable labels from cluster means
    cluster_means = df.groupby("segment")[cols_to_use].mean()
    overall_means = df[cols_to_use].mean()

    def describe_cluster(cluster_id):
        row   = cluster_means.loc[cluster_id]
        parts = []
        for col in cols_to_use[:3]:   # max 3 descriptors to keep labels short
            val  = row[col]
            mean = overall_means[col]
            level = "High" if val > mean * 1.15 else ("Low" if val < mean * 0.85 else "Mid")
            short_name = col.replace("_", " ").replace("payment value", "payment").replace("delivery days", "delivery")
            parts.append(f"{level} {short_name}")
        return " / ".join(parts)

    label_map = {i: describe_cluster(i) for i in range(k)}
    df["segment_label"] = df["segment"].map(label_map)

    # Print cluster summary
    print("\n Cluster summary:")
    for i in range(k):
        count = (df["segment"] == i).sum()
        print(f"  Segment {i} ({label_map[i]}): {count:,} orders  ({100*count/len(df):.1f}%)")

    return df


# ===========================================================================
# MODE 3: ANOMALY DETECTION
# ===========================================================================

def run_anomaly(df: pd.DataFrame, anomaly_on: list, contamination: float) -> pd.DataFrame:
    """
    Flag anomalous orders using IsolationForest.

    Output adds:
      is_anomaly      — 1 if anomalous, 0 if normal
      anomaly_score   — raw anomaly score (more negative = more anomalous)
    """

    print(f"\n Anomaly detection: contamination={contamination*100:.1f}%")

    num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    id_cols  = [c for c in df.columns if df[c].nunique() == len(df)]
    eligible = [c for c in num_cols if c not in id_cols]

    cols_to_use = anomaly_on if anomaly_on else eligible
    cols_to_use = [c for c in cols_to_use if c in df.columns]

    if not cols_to_use:
        print(" No valid columns found for anomaly detection.")
        return df

    print(f" Watching columns: {cols_to_use}")

    X = df[cols_to_use].copy()

    imputer = SimpleImputer(strategy="median")
    scaler  = StandardScaler()
    X_clean  = imputer.fit_transform(X)
    X_scaled = scaler.fit_transform(X_clean)

    iso = IsolationForest(contamination=contamination, random_state=42)
    raw_preds  = iso.fit_predict(X_scaled)    # -1 = anomaly, 1 = normal
    raw_scores = iso.decision_function(X_scaled)

    df = df.copy()
    df["is_anomaly"]    = (raw_preds == -1).astype(int)
    df["anomaly_score"] = raw_scores.round(4)

    n_anomalies = df["is_anomaly"].sum()
    print(f"\n Flagged {n_anomalies:,} anomalies out of {len(df):,} orders  ({100*n_anomalies/len(df):.1f}%)")

    # Show top 5 most extreme anomalies
    top = df[df["is_anomaly"] == 1].nsmallest(5, "anomaly_score")[cols_to_use + ["anomaly_score"]]
    print("\n Top 5 most anomalous orders:")
    print(top.to_string(index=False))

    return df


# ===========================================================================
# ENTRY POINT
# ===========================================================================

def main():

    args = parse_args()

    if not os.path.exists(args.csv_path):
        print(f"\n File not found: {args.csv_path}\n")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f" Mode     : {args.mode.upper()}")
    print(f" Input    : {args.csv_path}")
    print(f"{'='*60}")

    df = pd.read_csv(args.csv_path)
    print(f" Loaded {len(df):,} rows  x  {df.shape[1]} columns")

    # Run the selected mode
    if args.mode == "predict":
        result_df = run_predict(df, args.targets)

    elif args.mode == "segment":
        result_df = run_segment(df, args.segment_on, args.k)

    elif args.mode == "anomaly":
        result_df = run_anomaly(df, args.anomaly_on, args.contamination)

    # Save output
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_name = f"{args.mode}_output.csv"
    out_path = os.path.join(OUTPUT_DIR, out_name)
    result_df.to_csv(out_path, index=False)

    print(f"\n Output saved to: {out_path}")
    print(f" Rows: {len(result_df):,}  |  Columns: {result_df.shape[1]}")
    print(f"\n Done.\n")


if __name__ == "__main__":
    main()