# =============================================================================
# build_registry.py
# PURPOSE : Run this ONCE after the initial training pipeline completes.
#           It scans the models/ folder, reads each *_results.csv to find
#           the best score, and writes model_registry.json so that both
#           InferencePipeline and SchedulerPipeline know which models are live.
#
#           You only need to run this manually the first time.
#           After that, SchedulerPipeline keeps the registry updated
#           automatically on every retraining cycle.
# =============================================================================

import os
import json
import glob
import pandas as pd
from datetime import datetime


MODEL_DIR     = "models"
REGISTRY_PATH = os.path.join(MODEL_DIR, "model_registry.json")


def build_registry():

    print("\n Building model registry from saved results...\n")

    registry = {}

    # Find every results CSV in the models folder
    result_files = glob.glob(os.path.join(MODEL_DIR, "*_results.csv"))

    if not result_files:
        print(f" No result files found in '{MODEL_DIR}/'.")
        print(" Run run_pipeline.py first to train the models.")
        return

    for result_path in result_files:

        # Derive target name from filename: "models/review_score_results.csv"
        # → "review_score"
        filename    = os.path.basename(result_path)          # "review_score_results.csv"
        target_name = filename.replace("_results.csv", "")   # "review_score"

        model_path  = os.path.join(MODEL_DIR, f"{target_name}_best_model.pkl")

        if not os.path.exists(model_path):
            print(f" Skipping '{target_name}' — no .pkl found")
            continue

        results_df = pd.read_csv(result_path)

        # Detect problem type from column names
        if "rmse" in results_df.columns:
            # Regression — best model has the lowest RMSE
            problem_type = "regression"
            best_row     = results_df.loc[results_df["rmse"].idxmin()]
            best_score   = float(best_row["rmse"])
            norm_score   = round(1 / (1 + best_score), 6)
        else:
            # Classification — best model has the highest F1
            problem_type = "classification"
            best_row     = results_df.loc[results_df["f1"].idxmax()]
            best_score   = float(best_row["f1"])
            norm_score   = best_score

        model_name = str(best_row["model"])

        # Record encoder path if one was saved for this target
        encoder_path = os.path.join(MODEL_DIR, f"{target_name}_label_encoder.pkl")

        registry[target_name] = {
            "model_name"   : model_name,
            "model_path"   : model_path,
            "problem"      : problem_type,
            "best_score"   : round(best_score, 6),
            "norm_score"   : norm_score,
            "encoder_path" : encoder_path if os.path.exists(encoder_path) else None,
            "updated_at"   : datetime.now().isoformat(),
        }

        print(f"  {target_name:<30} {model_name:<15} {problem_type:<15} score={best_score:.4f}")

    # Write registry to disk
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(REGISTRY_PATH, "w") as f:
        json.dump(registry, f, indent=2)

    print(f"\n Registry written to: {REGISTRY_PATH}")
    print(f" {len(registry)} model(s) registered and ready for inference.")


if __name__ == "__main__":
    build_registry()