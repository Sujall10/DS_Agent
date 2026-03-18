# =============================================================================
# Scheduler_Pipeline.py
# PURPOSE : Triggered automatically by InferencePipeline when the incoming
#           data buffer reaches 25,000 rows.  It:
#             1. Pushes the buffered rows to PostgreSQL as new training data
#             2. Pulls the full combined dataset (original + all new batches)
#             3. Re-runs cleaning → feature engineering → model training
#             4. Compares new model scores against the currently saved scores
#             5. Overwrites the .pkl only if the new model is better
#             6. Updates model_registry.json with the winning model metadata
#             7. Appends a row to retrain_log.csv for audit / history
#
#           Design decisions
#           -----------------
#           - The registry (model_registry.json) is the single source of truth
#             for which model is "live". Inference always reads from it.
#           - A model is ONLY replaced if the new score beats the old score.
#             This prevents a bad batch of data from degrading the model.
#           - The full dataset (not just the new batch) is used for retraining
#             so the model improves cumulatively with each batch.
# =============================================================================

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

from DataBase.db_connection import get_engine
from agents.Cleaning_Data       import CleaningAgent
from agents.Feature_Engineering import FeatureEngineeringAgent
from agents.Decision_engine     import DecisionEngine
from agents.Model_Training      import ModelTrainingAgent


# Paths — must match what InferencePipeline and the original training use
MODEL_DIR      = "models"
REGISTRY_PATH  = os.path.join(MODEL_DIR, "model_registry.json")
RETRAIN_LOG    = os.path.join(MODEL_DIR, "retrain_log.csv")
FEATURE_CSV    = "Datas/features/cleaned_customer_features_features.csv"

# Table that accumulates all new incoming data in PostgreSQL
INCOMING_TABLE = "incoming_data_buffer"

# Table that holds the full combined training dataset
TRAINING_TABLE = "cleaned_customer_features"


class SchedulerPipeline:
    """
    Handles the automated retraining cycle triggered when 25,000 new rows
    have accumulated in the inference buffer.
    """

    def __init__(self):
        self.engine  = get_engine()
        self.registry = self._load_registry()

    # ------------------------------------------------------------------
    # PUBLIC : MAIN ENTRY POINT
    # ------------------------------------------------------------------

    def run(self, new_data_df: pd.DataFrame):
        """
        Execute the full retraining cycle.

        Parameters
        ----------
        new_data_df : pd.DataFrame
            The 25,000 (or more) new rows that just triggered this run.
        """

        print(f"\n{'='*60}")
        print(f" SCHEDULER PIPELINE — RETRAINING TRIGGERED")
        print(f" Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f" New rows  : {len(new_data_df):,}")
        print(f"{'='*60}\n")

        # -- STEP 1 : PUSH NEW ROWS TO POSTGRESQL -------------------------
        self._push_to_database(new_data_df)

        # -- STEP 2 : PULL FULL COMBINED TRAINING DATA --------------------
        full_df = self._pull_full_training_data()

        # -- STEP 3 : CLEAN + FEATURE ENGINEER THE FULL DATASET ----------
        feature_csv_path = self._run_cleaning_and_features(full_df)

        # -- STEP 4 : DETECT TARGETS --------------------------------------
        featured_df = pd.read_csv(feature_csv_path)
        engine_agent = DecisionEngine()
        targets      = engine_agent.get_all_targets(featured_df)

        # -- STEP 5 : RETRAIN EACH TARGET, COMPARE, SAVE IF BETTER -------
        trainer      = ModelTrainingAgent()
        retrain_rows = []

        for target_col, problem_type, label in targets:
            print(f"\n Retraining target: {target_col}  ({label})")

            try:
                result = trainer.train(
                    file_path     = feature_csv_path,
                    target_column = target_col,
                )

                old_score    = self.registry.get(target_col, {}).get("best_score", None)
                new_score    = result["score"]
                new_norm     = result["normalized_score"]
                model_name   = result["best_model"]

                improved     = self._is_improvement(
                    old_score    = old_score,
                    new_score    = new_score,
                    problem_type = problem_type,
                )

                if improved:
                    # New model is better — save it as the live model
                    new_model_path = f"{MODEL_DIR}/{target_col}_best_model.pkl"
                    self._update_registry(
                        target       = target_col,
                        model_name   = model_name,
                        model_path   = new_model_path,
                        problem_type = problem_type,
                        best_score   = new_score,
                        norm_score   = new_norm,
                    )
                    print(f"  Model IMPROVED: {old_score} → {new_score:.4f}  (saved)")
                else:
                    print(f"  No improvement: old={old_score:.4f}  new={new_score:.4f}  (kept old model)")

                # Log this retraining event regardless of outcome
                retrain_rows.append({
                    "timestamp"   : datetime.now().isoformat(),
                    "target"      : target_col,
                    "problem"     : problem_type,
                    "model_name"  : model_name,
                    "new_score"   : round(new_score, 6),
                    "old_score"   : round(old_score, 6) if old_score is not None else None,
                    "improved"    : improved,
                    "rows_used"   : len(full_df),
                })

            except Exception as e:
                print(f"  Retraining failed for '{target_col}': {e}")

        # -- STEP 6 : WRITE RETRAIN LOG -----------------------------------
        self._append_retrain_log(retrain_rows)

        print(f"\n Retraining cycle complete.")
        print(f" Registry updated at: {REGISTRY_PATH}")
        print(f" Retrain log at     : {RETRAIN_LOG}")

    # ------------------------------------------------------------------
    # PRIVATE : DATABASE OPERATIONS
    # ------------------------------------------------------------------

    def _push_to_database(self, new_data_df: pd.DataFrame):
        """
        Append the new rows to the PostgreSQL incoming buffer table.
        This keeps a permanent record of every batch that has come in.
        """

        print(f" Pushing {len(new_data_df):,} rows to PostgreSQL table '{INCOMING_TABLE}'...")

        new_data_df.to_sql(
            INCOMING_TABLE,
            self.engine,
            if_exists="append",   # always append — never overwrite history
            index=False,
            chunksize=5000,
        )

        print(f" Pushed successfully")

    def _pull_full_training_data(self) -> pd.DataFrame:
        """
        Pull the full combined training dataset: original training data
        UNION ALL incoming batches accumulated so far.
        This ensures retraining uses every row ever seen, not just the
        latest batch.
        """

        print(f" Pulling full training dataset from PostgreSQL...")

        query = f"""
            SELECT * FROM {TRAINING_TABLE}
            UNION ALL
            SELECT * FROM {INCOMING_TABLE}
        """

        try:
            full_df = pd.read_sql(query, self.engine)
        except Exception:
            # incoming_data_buffer might not exist yet on the first run
            # (shouldn't happen since we just pushed, but be safe)
            full_df = pd.read_sql(f"SELECT * FROM {TRAINING_TABLE}", self.engine)

        print(f" Full training dataset: {len(full_df):,} rows")

        return full_df

    # ------------------------------------------------------------------
    # PRIVATE : RUN CLEANING + FEATURES ON COMBINED DATA
    # ------------------------------------------------------------------

    def _run_cleaning_and_features(self, full_df: pd.DataFrame) -> str:
        """
        Save the combined data to a temp CSV, run CleaningAgent, then
        FeatureEngineeringAgent, and return the path to the features CSV.

        We save to a temp CSV first because CleaningAgent reads from a file
        path — this avoids changing that agent's interface.
        """

        print(f"\n Re-running cleaning + feature engineering on combined data...")

        # Save raw combined data to a temp file for CleaningAgent
        os.makedirs("Datas/processed", exist_ok=True)
        temp_path = "Datas/processed/retrain_combined_raw.csv"
        full_df.to_csv(temp_path, index=False)

        # Clean
        cleaner  = CleaningAgent()
        cleaner.clean_data(temp_path)
        # clean_data saves to 'cleaned_customer_features' table in DB

        # Feature engineer
        fe = FeatureEngineeringAgent()
        fe.auto_feature_engineering("cleaned_customer_features")
        # saves to 'cleaned_customer_features_features' table and CSV

        return FEATURE_CSV

    # ------------------------------------------------------------------
    # PRIVATE : SCORE COMPARISON
    # ------------------------------------------------------------------

    def _is_improvement(
        self,
        old_score   : float | None,
        new_score   : float,
        problem_type: str,
    ) -> bool:
        """
        Decide whether the new model is better than the currently saved one.

        Rules:
          - If there is no old model (first time training this target) → always save
          - Classification: higher F1 is better
          - Regression: lower RMSE is better
        """

        if old_score is None:
            return True   # No existing model — always save the first one

        if problem_type == "classification":
            return new_score > old_score        # higher F1 = better
        else:
            return new_score < old_score        # lower RMSE = better

    # ------------------------------------------------------------------
    # PRIVATE : REGISTRY OPERATIONS
    # ------------------------------------------------------------------

    def _load_registry(self) -> dict:
        """
        Load the model registry from disk.
        Returns an empty dict if the file doesn't exist yet.
        """

        if not os.path.exists(REGISTRY_PATH):
            return {}

        with open(REGISTRY_PATH, "r") as f:
            return json.load(f)

    def _update_registry(
        self,
        target      : str,
        model_name  : str,
        model_path  : str,
        problem_type: str,
        best_score  : float,
        norm_score  : float,
    ):
        """
        Update the in-memory registry dict and write it back to disk.
        This is the single source of truth for which model is "live".
        InferencePipeline reads this registry to know which .pkl to load.
        """

        os.makedirs(MODEL_DIR, exist_ok=True)

        self.registry[target] = {
            "model_name"  : model_name,
            "model_path"  : model_path,
            "problem"     : problem_type,
            "best_score"  : round(best_score, 6),
            "norm_score"  : round(norm_score, 6),
            "updated_at"  : datetime.now().isoformat(),
        }

        with open(REGISTRY_PATH, "w") as f:
            json.dump(self.registry, f, indent=2)

    # ------------------------------------------------------------------
    # PRIVATE : RETRAIN LOG
    # ------------------------------------------------------------------

    def _append_retrain_log(self, rows: list):
        """
        Append one row per target to the retrain log CSV.
        Creates the file on first run, appends on subsequent runs.
        This gives a full audit trail of every retraining event.
        """

        if not rows:
            return

        log_df = pd.DataFrame(rows)

        if os.path.exists(RETRAIN_LOG):
            log_df.to_csv(RETRAIN_LOG, mode="a", header=False, index=False)
        else:
            log_df.to_csv(RETRAIN_LOG, mode="w", header=True, index=False)

        print(f" Logged {len(rows)} retraining event(s) to {RETRAIN_LOG}")