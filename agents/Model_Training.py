# =============================================================================
# Model_Training.py
# PURPOSE : Train multiple ML models against a given target column, compare
#           their performance, save the best model to disk, and return a
#           summary dictionary.
#
#           Workflow
#           ---------
#           1.  Load CSV
#           2.  Drop ID columns (all-unique values)
#           3.  Drop high-cardinality text columns (prevent RAM explosion)
#           4.  Drop columns DERIVED from the target (prevent data leakage)
#           5.  Split X / y
#           6.  One-hot encode remaining low-cardinality text columns
#           7.  Fill any remaining NaN in features (median fill)
#           8.  Detect problem type (classification vs regression)
#           9.  For classification: round float labels + encode with LabelEncoder
#           10. Train / test split (80/20)
#           11. Scale features with StandardScaler
#           12. Train all candidate models and collect metrics
#           13. Pick the best model (highest F1 for classification,
#               lowest RMSE for regression)
#           14. Save all results to models/<target>_results.csv
#           15. Save best model to models/<target>_best_model.pkl
#           16. Return a summary dictionary
# =============================================================================

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing   import StandardScaler, LabelEncoder
from sklearn.model_selection  import train_test_split
from sklearn.metrics          import (
    accuracy_score, f1_score, precision_score, recall_score,
    mean_squared_error, r2_score,
)

# Classification models
from sklearn.linear_model import LogisticRegression
from sklearn.tree         import DecisionTreeClassifier
from sklearn.ensemble     import (
    RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
)
from sklearn.naive_bayes  import GaussianNB
from sklearn.svm          import SVC
from sklearn.neighbors    import KNeighborsClassifier
from xgboost              import XGBClassifier

# Regression models
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree         import DecisionTreeRegressor
from sklearn.ensemble     import RandomForestRegressor
from xgboost              import XGBRegressor


class ModelTrainingAgent:
    """
    Trains a suite of ML models on a given target column and selects the best.
    """

    def __init__(self):
        pass

    # ------------------------------------------------------------------
    # HELPER : DETECT PROBLEM TYPE
    # ------------------------------------------------------------------

    def detect_problem_type(self, y: pd.Series) -> str:
        """
        Decide whether the target is classification or regression.
        Rule: fewer than 10 distinct values = classification, else regression.
        """
        return "classification" if y.nunique() < 10 else "regression"

    # ------------------------------------------------------------------
    # MAIN METHOD
    # ------------------------------------------------------------------

    def train(self, file_path: str, target_column: str) -> dict:
        """
        Run the full training pipeline for one target column.

        Parameters
        ----------
        file_path     : str   Path to the cleaned feature CSV.
        target_column : str   Name of the column we want to predict.

        Returns
        -------
        dict  with keys: target, problem, best_model, score, normalized_score
        """

        print(f"\n{'='*60}")
        print(f" Training models for target: '{target_column}'")
        print(f"{'='*60}\n")

        df = pd.read_csv(file_path)

        # -- STEP 1 : DROP ID COLUMNS (all-unique values) ------------------
        # Columns where every row is unique carry no predictive signal.
        id_columns = [col for col in df.columns if df[col].nunique() == len(df)]
        df = df.drop(columns=id_columns, errors="ignore")

        # -- STEP 2 : DROP HIGH-CARDINALITY TEXT COLUMNS -------------------
        # pd.get_dummies() creates one binary column per unique string value.
        # A text column with 99,440 unique values expands into a
        # 103,494 x 99,440 bool matrix (~9.5 GB) and crashes RAM.
        # Rule: drop any text column with more than MAX_CATEGORIES unique values.
        # Safe columns like order_status (8) and customer_state (27) are kept.
        MAX_CATEGORIES = 50

        high_cardinality_cols = [
            col for col in df.select_dtypes(include=["object"]).columns
            if df[col].nunique() > MAX_CATEGORIES
        ]

        if high_cardinality_cols:
            print(f" Dropping high-cardinality columns (>{MAX_CATEGORIES} unique): "
                  f"{high_cardinality_cols}")
            df = df.drop(columns=high_cardinality_cols, errors="ignore")

        # -- STEP 3 : DROP COLUMNS DERIVED FROM THE TARGET (data leakage) --
        #
        # WHY THIS MATTERS
        # ----------------
        # Feature engineering created _log, _bin, and _x_ columns FROM the
        # original columns. If we are predicting delivery_days, then:
        #   - delivery_days_log   = log(delivery_days)  <- directly encodes the answer
        #   - delivery_days_bin   = bucket of delivery_days <- directly encodes the answer
        #   - delivery_days_x_payment_value = delivery_days * payment_value
        #
        # Including these in X lets the model reverse the transformation and
        # perfectly reconstruct the target without learning anything real.
        # This is "data leakage" -- it produces R2=1.0 and F1=1.0 scores that
        # are completely fake and useless on real unseen data.
        #
        # Rule: drop any column whose name starts with <target>_ (catches
        # _log, _bin) or that is an interaction term where the target is
        # one of the two factors (split on _x_).
        leakage_cols = [
            col for col in df.columns
            if col != target_column and (
                col.startswith(target_column + "_")
                or (
                    "_x_" in col and
                    target_column in col.split("_x_")
                )
            )
        ]

        if leakage_cols:
            print(f" Dropping leakage columns derived from '{target_column}': "
                  f"{leakage_cols}")
            df = df.drop(columns=leakage_cols, errors="ignore")

        # -- STEP 4 : SPLIT FEATURES (X) AND TARGET (y) -------------------
        X = df.drop(columns=[target_column])
        y = df[target_column]

        # -- STEP 5 : ONE-HOT ENCODE REMAINING TEXT COLUMNS ---------------
        # Only low-cardinality text columns remain now, so the expansion
        # is small (e.g. order_status adds 7 columns, customer_state adds 26).
        X = pd.get_dummies(X, drop_first=True)

        # -- STEP 6 : FILL ANY REMAINING NaN IN FEATURES ------------------
        # WHY THE PREVIOUS APPROACH FAILED:
        # The _bin columns were saved as strings to fix the PostgreSQL Interval
        # error. When read back from CSV, they are object dtype. get_dummies()
        # converts the string "nan" into actual NaN in the dummy columns.
        # SimpleImputer then skips any column that is ENTIRELY NaN (e.g.
        # total_items_bin, which is all-NaN because total_items was capped to
        # a constant [1.0, 1.0]), and returns an array with one fewer column.
        # Rebuilding the DataFrame with the original column list then crashes:
        #   "Shape of passed values is (N, 66), indices imply (N, 67)"
        #
        # Fix (two steps):
        #   1. Drop columns that are 100% NaN BEFORE imputing -- they carry
        #      zero information and SimpleImputer cannot handle them anyway.
        #   2. Rebuild the DataFrame from the columns that actually survived
        #      imputation (not the original full list).
        from sklearn.impute import SimpleImputer

        # Step 6a: drop fully-empty columns
        all_nan_cols = [col for col in X.columns if X[col].isna().all()]
        if all_nan_cols:
            print(f" Dropping fully-NaN columns (no data to impute): {all_nan_cols}")
            X = X.drop(columns=all_nan_cols)

        # Step 6b: impute remaining NaN with column median
        surviving_cols = X.columns.tolist()
        imputer = SimpleImputer(strategy="median")
        X_array = imputer.fit_transform(X)
        X = pd.DataFrame(X_array, columns=surviving_cols, index=X.index)

        # -- STEP 7 : DETECT PROBLEM TYPE ----------------------------------
        problem_type = self.detect_problem_type(y)
        print(f" Problem type detected: {problem_type}\n")

        # -- STEP 8 : FOR CLASSIFICATION -- CLEAN AND ENCODE LABELS --------
        # Cleaning filled missing review_score values with the column mean
        # (e.g. 4.0833), turning integer class labels (1-5) into floats.
        # Classifiers like DecisionTree and XGBoost reject float class labels.
        #
        # Also: order_status is a plain text column ("delivered", "shipped").
        # Calling y.round().astype(int) on text crashes with:
        #   "invalid literal for int() with base 10: 'delivered'"
        #
        # Fix:
        #   a) Only round if the target is already numeric (not text).
        #   b) Apply LabelEncoder to ALL classification targets so classes
        #      are always clean 0-based integers regardless of original type.
        #   c) SAVE the LabelEncoder to disk so Inference can decode
        #      predictions back to original labels ("delivered", score 4, etc.)
        label_encoder = None
        if problem_type == "classification":
            if pd.api.types.is_numeric_dtype(y):
                # Round float labels like 4.0833 to nearest integer (4)
                y = y.round().astype(int)
            label_encoder = LabelEncoder()
            y = pd.Series(label_encoder.fit_transform(y), index=y.index)
            print(f" Classes after label encoding: {sorted(y.unique())}")
            print(f" Original classes: {list(label_encoder.classes_)}")

        # -- STEP 9 : TRAIN / TEST SPLIT -----------------------------------
        # 80% of rows used to train, 20% held back to evaluate.
        # random_state=42 makes the split reproducible.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # -- STEP 10 : SCALE FEATURES -------------------------------------
        # StandardScaler transforms each column to mean=0, std=1.
        # IMPORTANT: fit ONLY on training data, then apply the same
        # transformation to test data. Fitting on test data would leak
        # information about the test set into the model.
        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

        # -- STEP 11 : TRAIN ALL MODELS -----------------------------------
        if problem_type == "classification":
            results, best_model, best_model_name, best_score = \
                self._train_classifiers(X_train, X_test, y_train, y_test)
            normalised_score = best_score          # F1 is already 0-1

        else:
            results, best_model, best_model_name, best_score = \
                self._train_regressors(X_train, X_test, y_train, y_test)
            normalised_score = 1 / (1 + best_score)   # lower RMSE = higher score

        # -- STEP 12 : SAVE RESULTS AND BEST MODEL ------------------------
        os.makedirs("models", exist_ok=True)

        results_df   = pd.DataFrame(results)
        results_path = f"models/{target_column}_results.csv"
        results_df.to_csv(results_path, index=False)

        model_path = f"models/{target_column}_best_model.pkl"
        joblib.dump(best_model, model_path)

        # Save the LabelEncoder for classification targets so inference can
        # decode integer predictions (0, 1, 2) back to original labels
        # ("delivered", score 4, etc.)
        if label_encoder is not None:
            encoder_path = f"models/{target_column}_label_encoder.pkl"
            joblib.dump(label_encoder, encoder_path)
            print(f" Encoder saved : {encoder_path}")

        print(f"\n Best model  : {best_model_name}  (score = {best_score:.4f})")
        print(f" Model saved : {model_path}")
        print(f" Results CSV : {results_path}")

        return {
            "target"           : target_column,
            "problem"          : problem_type,
            "best_model"       : best_model_name,
            "score"            : best_score,
            "normalized_score" : normalised_score,
        }

    # ------------------------------------------------------------------
    # PRIVATE : TRAIN CLASSIFICATION MODELS
    # ------------------------------------------------------------------

    def _train_classifiers(self, X_train, X_test, y_train, y_test):
        """
        Train every classification model and return the best by F1 score.
        """

        candidate_models = {
            "Logistic"     : LogisticRegression(max_iter=1000),
            "DecisionTree" : DecisionTreeClassifier(),
            "RandomForest" : RandomForestClassifier(),
            "AdaBoost"     : AdaBoostClassifier(),
            "GradientBoost": GradientBoostingClassifier(),
            "XGBoost"      : XGBClassifier(use_label_encoder=False, eval_metric="logloss"),
            "NaiveBayes"   : GaussianNB(),
            "SVM"          : SVC(),
            "KNN"          : KNeighborsClassifier(),
        }

        results         = []
        best_model      = None
        best_model_name = None
        best_f1         = None

        for model_name, model in candidate_models.items():
            try:
                model.fit(X_train, y_train)
                predictions = model.predict(X_test)

                accuracy  = accuracy_score(y_test, predictions)
                f1        = f1_score(y_test, predictions, average="weighted")
                # zero_division=0 silences the warning when a class has no predictions
                precision = precision_score(y_test, predictions, average="weighted",
                                            zero_division=0)
                recall    = recall_score(y_test, predictions, average="weighted",
                                         zero_division=0)

                print(f"  {model_name:<15} Accuracy={accuracy:.4f}  F1={f1:.4f}")

                results.append({
                    "model"    : model_name,
                    "accuracy" : accuracy,
                    "f1"       : f1,
                    "precision": precision,
                    "recall"   : recall,
                })

                if best_f1 is None or f1 > best_f1:
                    best_f1         = f1
                    best_model      = model
                    best_model_name = model_name

            except Exception as error:
                print(f"  {model_name:<15} failed: {error}")

        return results, best_model, best_model_name, best_f1

    # ------------------------------------------------------------------
    # PRIVATE : TRAIN REGRESSION MODELS
    # ------------------------------------------------------------------

    def _train_regressors(self, X_train, X_test, y_train, y_test):
        """
        Train every regression model and return the best by lowest RMSE.
        """

        candidate_models = {
            "Linear"      : LinearRegression(),
            "Ridge"       : Ridge(),
            "Lasso"       : Lasso(),
            "DecisionTree": DecisionTreeRegressor(),
            "RandomForest": RandomForestRegressor(),
            "XGBoost"     : XGBRegressor(),
        }

        results         = []
        best_model      = None
        best_model_name = None
        best_rmse       = None

        for model_name, model in candidate_models.items():
            try:
                model.fit(X_train, y_train)
                predictions = model.predict(X_test)

                rmse = np.sqrt(mean_squared_error(y_test, predictions))
                r2   = r2_score(y_test, predictions)

                print(f"  {model_name:<15} RMSE={rmse:.4f}  R2={r2:.4f}")

                results.append({
                    "model": model_name,
                    "rmse" : rmse,
                    "r2"   : r2,
                })

                if best_rmse is None or rmse < best_rmse:
                    best_rmse       = rmse
                    best_model      = model
                    best_model_name = model_name

            except Exception as error:
                print(f"  {model_name:<15} failed: {error}")

        return results, best_model, best_model_name, best_rmse