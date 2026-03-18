# =============================================================================
# Inference_Pipeline.py
# PURPOSE : Accept a CSV file uploaded by the user, run it through the same
#           cleaning and feature engineering steps used during training, load
#           the best saved model for each target, produce predictions, and
#           return a results CSV.
#
#           Additionally: every row processed is added to an in-memory buffer.
#           When the buffer reaches BUFFER_TRIGGER_SIZE rows the Scheduler
#           Pipeline is notified so it can push the data to PostgreSQL and
#           trigger a retraining run.
#
#           Workflow
#           ---------
#           1.  Load uploaded CSV
#           2.  Apply the same cleaning rules as CleaningAgent
#           3.  Apply the same feature engineering as FeatureEngineeringAgent
#           4.  For each target in the model registry:
#                 a. Load the saved .pkl model
#                 b. Load the saved LabelEncoder (if classification target)
#                 c. Prepare X (drop leakage, high-cardinality, NaN)
#                 d. Run model.predict()
#                 e. Decode integer predictions → readable labels
#                 f. Attach predictions as a new column
#           5.  Save predictions_output.csv
#           6.  Append raw incoming rows to the shared buffer
#           7.  If buffer >= BUFFER_TRIGGER_SIZE → call SchedulerPipeline
#
#           NOTE: This class handles the buffer and retraining trigger.
#                 For the full user-facing interface (predict / segment /
#                 anomaly modes), use run_inference.py instead.
# =============================================================================

import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.impute        import SimpleImputer
from sklearn.preprocessing import LabelEncoder

from DataBase.db_connection import get_engine


# How many new rows must accumulate before a retrain is triggered
BUFFER_TRIGGER_SIZE = 25_000

# Where models and metadata live
MODEL_DIR     = "models"
REGISTRY_PATH = os.path.join(MODEL_DIR, "model_registry.json")
OUTPUT_DIR    = "Datas/predictions"

# Classification columns that must use MODE fill (not mean) so that
# class labels stay as clean integers, not floats like 4.083
CLASSIFICATION_COLUMNS = {"review_score", "order_status", "payment_installments"}


class InferencePipeline:
    """
    Runs predictions on new data using the best saved models, and feeds
    incoming rows into the retraining buffer.
    """

    # Shared in-memory buffer — persists for the lifetime of the process.
    # In a web server this would be replaced by a database-backed queue,
    # but for a local pipeline a class-level list is clean and simple.
    _buffer: list = []

    def __init__(self):
        self.engine   = get_engine()
        self.registry = self._load_registry()

    # ------------------------------------------------------------------
    # PUBLIC : MAIN ENTRY POINT
    # ------------------------------------------------------------------

    def predict(self, csv_path: str) -> str:
        """
        Run the full inference pipeline on a CSV file.

        Parameters
        ----------
        csv_path : str
            Path to the uploaded CSV file from the user.

        Returns
        -------
        str
            Path to the output CSV that contains the original columns plus
            one new prediction column per active target.
        """

        print(f"\n{'='*60}")
        print(f" INFERENCE PIPELINE")
        print(f"{'='*60}\n")
        print(f" Input file : {csv_path}")

        # -- STEP 1 : LOAD RAW CSV ----------------------------------------
        raw_df = pd.read_csv(csv_path)
        print(f" Loaded {len(raw_df):,} rows  x  {raw_df.shape[1]} columns")

        # -- STEP 2 : CLEAN (same rules as CleaningAgent) -----------------
        cleaned_df = self._clean(raw_df.copy())

        # -- STEP 3 : FEATURE ENGINEERING (same rules as training) --------
        featured_df = self._engineer_features(cleaned_df.copy())

        # -- STEP 4 : PREDICT FOR EACH REGISTERED TARGET ------------------
        results_df = raw_df.copy()   # output keeps original columns only

        if not self.registry:
            print(" No models found in registry. Run the training pipeline first.")
            return None

        for target, meta in self.registry.items():
            model_path = meta["model_path"]

            if not os.path.exists(model_path):
                print(f" Skipping '{target}' — model file not found: {model_path}")
                continue

            print(f"\n Predicting: {target}  (model: {meta['model_name']})")

            try:
                predictions = self._predict_single_target(
                    df           = featured_df.copy(),
                    target       = target,
                    model_path   = model_path,
                    problem_type = meta["problem"],
                    encoder_path = meta.get("encoder_path"),
                )
                results_df[f"predicted_{target}"] = predictions
                print(f"  Done — {len(predictions):,} predictions generated")

            except Exception as e:
                print(f"  Failed for '{target}': {e}")

        # -- STEP 5 : SAVE PREDICTIONS CSV --------------------------------
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        output_path = os.path.join(OUTPUT_DIR, "predictions_output.csv")
        results_df.to_csv(output_path, index=False)
        print(f"\n Predictions saved to: {output_path}")

        # -- STEP 6 : ADD RAW ROWS TO BUFFER (for retraining) -------------
        self._add_to_buffer(raw_df)

        return output_path

    # ------------------------------------------------------------------
    # PRIVATE : CLEANING  (mirrors CleaningAgent logic exactly)
    # ------------------------------------------------------------------

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the same cleaning transformations used during training so that
        inference data has the same structure the models expect.

        KEY RULE: classification columns (review_score, order_status,
        payment_installments) are filled with MODE not MEAN.
        Mean-fill creates floats like 4.083 which break classifiers.
        This matches the fix applied in Cleaning_Data.py.
        """

        print("\n Cleaning incoming data...")

        # Fill missing values
        for col in df.columns:
            if df[col].isnull().sum() > 0:

                if col in CLASSIFICATION_COLUMNS:
                    # Mode fill keeps class labels as clean integers
                    mode = df[col].mode()
                    df[col] = df[col].fillna(mode[0] if not mode.empty else 0)

                elif df[col].dtype in ["int64", "float64"]:
                    df[col] = df[col].fillna(df[col].mean())

                else:
                    mode = df[col].mode()
                    df[col] = df[col].fillna(mode[0] if not mode.empty else "Unknown")

        # Cap outliers using IQR — same fences as training
        # GUARD: skip columns where IQR=0 (already constant after previous capping)
        num_cols = df.select_dtypes(include=["int64", "float64"]).columns
        id_cols  = [c for c in df.columns if df[c].nunique() == len(df)]

        for col in num_cols:
            if col in id_cols:
                continue
            Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            IQR    = Q3 - Q1
            if IQR == 0:
                continue   # constant column — skip, do not clip
            df[col] = df[col].clip(lower=Q1 - 1.5 * IQR, upper=Q3 + 1.5 * IQR)

        return df

    # ------------------------------------------------------------------
    # PRIVATE : FEATURE ENGINEERING  (mirrors FeatureEngineeringAgent)
    # ------------------------------------------------------------------

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the same feature engineering used during training.
        Uses labels=False for qcut so bins are integers (0-4), not
        Interval objects — avoids the all-NaN bin column problem.
        """

        print(" Engineering features...")

        num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
        cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
        id_cols  = [c for c in df.columns if df[c].nunique() == len(df)]

        # Numeric: log transform + quantile bins (integer labels, not Intervals)
        for col in num_cols:
            if col in id_cols:
                continue
            df[f"{col}_log"] = np.log1p(df[col].clip(lower=0))
            df[f"{col}_bin"] = pd.qcut(
                df[col], q=5, duplicates="drop", labels=False
            ).astype("Int64")   # Int64 supports NaN without crashing

        # Categorical: frequency encoding
        for col in cat_cols:
            if col in id_cols:
                continue
            freq = df[col].value_counts()
            df[f"{col}_freq"] = df[col].map(freq).fillna(0).astype(int)

        # Interaction terms (first two eligible numeric columns)
        eligible = [c for c in num_cols if c not in id_cols]
        if len(eligible) >= 2:
            df[f"{eligible[0]}_x_{eligible[1]}"] = df[eligible[0]] * df[eligible[1]]
        if len(eligible) >= 3:
            df[f"{eligible[1]}_x_{eligible[2]}"] = df[eligible[1]] * df[eligible[2]]

        return df

    # ------------------------------------------------------------------
    # PRIVATE : PREDICT FOR ONE TARGET
    # ------------------------------------------------------------------

    def _predict_single_target(
        self,
        df           : pd.DataFrame,
        target       : str,
        model_path   : str,
        problem_type : str,
        encoder_path : str | None = None,
    ) -> np.ndarray:
        """
        Prepare features for one target, run the saved model, and decode
        classification predictions back to readable labels.

        Parameters
        ----------
        df           : engineered feature DataFrame
        target       : name of the target column being predicted
        model_path   : path to the .pkl model file
        problem_type : "classification" or "regression"
        encoder_path : path to the saved LabelEncoder .pkl (classification only)
        """

        model = joblib.load(model_path)

        # Drop the target itself if it exists in the inference data
        if target in df.columns:
            df = df.drop(columns=[target])

        # Drop ID columns (all-unique values carry no signal)
        id_cols = [c for c in df.columns if df[c].nunique() == len(df)]
        df = df.drop(columns=id_cols, errors="ignore")

        # Drop high-cardinality text columns (same threshold as training = 50)
        MAX_CATEGORIES = 50
        high_card = [
            c for c in df.select_dtypes(include=["object"]).columns
            if df[c].nunique() > MAX_CATEGORIES
        ]
        df = df.drop(columns=high_card, errors="ignore")

        # Drop columns derived from the target — these cause data leakage
        # e.g. predicting delivery_days should not use delivery_days_log
        leakage = [
            c for c in df.columns
            if c.startswith(target + "_") or
               ("_x_" in c and target in c.split("_x_"))
        ]
        df = df.drop(columns=leakage, errors="ignore")

        # One-hot encode remaining low-cardinality text columns
        X = pd.get_dummies(df, drop_first=True)

        # Drop all-NaN columns before imputing (SimpleImputer cannot handle them)
        all_nan = [c for c in X.columns if X[c].isna().all()]
        if all_nan:
            X = X.drop(columns=all_nan)

        # Impute remaining NaN with column median
        surviving_cols = X.columns.tolist()
        imputer        = SimpleImputer(strategy="median")
        X_array        = imputer.fit_transform(X)
        X              = pd.DataFrame(X_array, columns=surviving_cols, index=X.index)

        # Align columns to exactly what the model was trained on.
        # Missing columns are added as 0 (unseen category).
        # Extra columns are dropped.
        if hasattr(model, "feature_names_in_"):
            expected = list(model.feature_names_in_)
            for col in expected:
                if col not in X.columns:
                    X[col] = 0
            X = X[expected]

        # Run prediction
        raw_predictions = model.predict(X)

        # -- DECODE CLASSIFICATION PREDICTIONS ----------------------------
        # During training, LabelEncoder converted original labels to integers:
        #   "delivered" → 0,  "canceled" → 1,  score 3 → 0,  score 4 → 1, etc.
        # We saved the encoder alongside the model for exactly this purpose.
        # Load it here and call inverse_transform so the user sees readable
        # values like "delivered" or "4" instead of just "0" or "1".
        if problem_type == "classification" and encoder_path:
            if os.path.exists(encoder_path):
                encoder         = joblib.load(encoder_path)
                raw_predictions = encoder.inverse_transform(
                    raw_predictions.astype(int)
                )
                print(f"  Decoded to original labels: {list(encoder.classes_)}")
            else:
                print(f"  Warning: encoder not found at {encoder_path} — "
                      f"returning integer-encoded predictions")

        return raw_predictions

    # ------------------------------------------------------------------
    # PRIVATE : BUFFER MANAGEMENT
    # ------------------------------------------------------------------

    def _add_to_buffer(self, raw_df: pd.DataFrame):
        """
        Append incoming raw rows to the shared in-memory buffer.
        When the buffer reaches BUFFER_TRIGGER_SIZE rows, fire the
        Scheduler Pipeline to push data to PostgreSQL and retrain.
        """

        InferencePipeline._buffer.extend(raw_df.to_dict(orient="records"))
        current_size = len(InferencePipeline._buffer)

        print(f"\n Buffer: {current_size:,} / {BUFFER_TRIGGER_SIZE:,} rows accumulated")

        if current_size >= BUFFER_TRIGGER_SIZE:
            print(f" Buffer reached {BUFFER_TRIGGER_SIZE:,} rows — triggering retraining!")

            # Import here to avoid circular imports at module load time
            from agents.Scheduler_pipeline import SchedulerPipeline

            buffer_df = pd.DataFrame(InferencePipeline._buffer)

            # Clear the buffer BEFORE retraining so new data is not duplicated
            # if the scheduler reads from the buffer during its run
            InferencePipeline._buffer = []
            print(" Buffer cleared")

            scheduler = SchedulerPipeline()
            scheduler.run(new_data_df=buffer_df)

    # ------------------------------------------------------------------
    # PRIVATE : REGISTRY
    # ------------------------------------------------------------------

    def _load_registry(self) -> dict:
        """
        Load the model registry JSON which maps each target to its best
        model path, model name, problem type, score, and encoder path.
        Returns an empty dict if the registry doesn't exist yet.
        """

        if not os.path.exists(REGISTRY_PATH):
            print(f" No model registry found at {REGISTRY_PATH}")
            print(" Run run_pipeline.py first to train the models.")
            return {}

        with open(REGISTRY_PATH, "r") as f:
            registry = json.load(f)

        print(f" Loaded registry: {len(registry)} active target(s)")
        for target, meta in registry.items():
            encoder_note = " + encoder" if meta.get("encoder_path") else ""
            print(f"   {target:<25} {meta['model_name']:<15} "
                  f"score={meta['best_score']:.4f}{encoder_note}")

        return registry