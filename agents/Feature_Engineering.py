# =============================================================================
# Feature_Engineering.py
# PURPOSE : Automatically generate new, ML-ready features from an existing
#           database table and save the enriched data both to CSV and back
#           to the database.
#
#           New features created (per column type)
#           ────────────────────────────────────────
#           Datetime columns → year, month, day, weekday  (then drop original)
#           Numeric columns  → log-transform, quantile bin
#           Categorical cols → frequency-encoding (how often each value appears)
#           Numeric pairs    → interaction term (col_A × col_B) for first 2 cols
# =============================================================================

import os
import numpy as np
import pandas as pd
from DataBase.db_connection import get_engine


class FeatureEngineeringAgent:
    """
    Reads a table from PostgreSQL, engineers new features, saves the result
    to a CSV file and writes it back to the database.
    """

    def __init__(self):
        # Establish a connection to the PostgreSQL database
        self.engine = get_engine()

    # ------------------------------------------------------------------
    # PUBLIC METHOD
    # ------------------------------------------------------------------

    def auto_feature_engineering(self, table_name: str) -> pd.DataFrame:
        """
        Load a table, create new features automatically, then save results.

        Parameters
        ----------
        table_name : str
            The PostgreSQL table to load and enrich.

        Returns
        -------
        pd.DataFrame
            The original DataFrame extended with all new feature columns.
        """

        print(f"\n Auto Feature Engineering on table: '{table_name}'\n")

        df = pd.read_sql(f"SELECT * FROM {table_name}", self.engine)
        print(f"Original shape: {df.shape[0]:,} rows  ×  {df.shape[1]} columns")

        # ── DETECT COLUMN CATEGORIES ─────────────────────────────────
        numeric_columns     = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
        categorical_columns = df.select_dtypes(include=["object"]).columns.tolist()
        datetime_columns    = self._detect_datetime_columns(df)

        # ID columns should be excluded from all feature transformations
        id_columns = [col for col in df.columns if df[col].nunique() == len(df)]

        print(f"\n Numeric columns     : {numeric_columns}")
        print(f" Categorical columns : {categorical_columns}")
        print(f" Datetime columns    : {datetime_columns}")
        print(f" ID columns (skipped): {id_columns}")

        # ── STEP 1 : DATETIME FEATURES ────────────────────────────────
        df = self._create_datetime_features(df, datetime_columns)

        # ── STEP 2 : NUMERIC FEATURES ─────────────────────────────────
        df = self._create_numeric_features(df, numeric_columns, id_columns)

        # ── STEP 3 : CATEGORICAL FEATURES ────────────────────────────
        df = self._create_categorical_features(df, categorical_columns, id_columns)

        # ── STEP 4 : INTERACTION FEATURES ────────────────────────────
        df = self._create_interaction_features(df, numeric_columns, id_columns)

        # ── STEP 5 : DROP ORIGINAL DATETIME COLUMNS ──────────────────
        # The raw datetime columns are replaced by the extracted components above
        df = df.drop(columns=datetime_columns, errors="ignore")

        # ── STEP 6 : SAVE CSV ─────────────────────────────────────────
        os.makedirs("Datas/features", exist_ok=True)
        csv_output_path = f"Datas/features/{table_name}_features.csv"
        df.to_csv(csv_output_path, index=False)
        print(f"\n Features CSV saved at: {csv_output_path}")

        # ── STEP 7 : CONVERT INTERVAL COLUMNS BEFORE SAVING TO DB ────
        # pd.qcut() creates pandas Interval objects (e.g. Interval(6.0, 8.0)).
        # PostgreSQL / psycopg2 cannot store this type and will raise a
        # ProgrammingError.  Converting to plain strings fixes this.
        df_for_db = self._convert_intervals_to_strings(df)

        # ── STEP 8 : SAVE TO POSTGRESQL ───────────────────────────────
        df_for_db.to_sql(
            f"{table_name}_features",
            self.engine,
            if_exists="replace",
            index=False,
        )
        print(f" Saved to database as table '{table_name}_features'")

        print("\n Feature engineering complete!")
        print(f"New shape: {df.shape[0]:,} rows  ×  {df.shape[1]} columns")

        return df

    # ------------------------------------------------------------------
    # PRIVATE HELPER METHODS
    # ------------------------------------------------------------------

    def _detect_datetime_columns(self, df: pd.DataFrame) -> list:
        """
        Find columns whose names contain 'date' or 'timestamp' and attempt
        to parse them as datetime.  Returns the list of successfully parsed
        datetime column names (the DataFrame is mutated in-place).
        """

        datetime_cols = []

        for col in df.columns:
            if "date" in col.lower() or "timestamp" in col.lower():
                try:
                    df[col] = pd.to_datetime(df[col])
                    datetime_cols.append(col)
                except Exception:
                    pass  # column looked like a date but couldn't be parsed — skip it

        return datetime_cols

    def _create_datetime_features(self, df: pd.DataFrame, datetime_columns: list) -> pd.DataFrame:
        """
        For each datetime column, extract year, month, day, and weekday as
        separate integer columns.  Example: 'order_purchase_timestamp_month'.
        """

        print("\n── Step 1: Datetime Features ────────────────────────────")

        for col in datetime_columns:
            df[f"{col}_year"]    = df[col].dt.year
            df[f"{col}_month"]   = df[col].dt.month
            df[f"{col}_day"]     = df[col].dt.day
            df[f"{col}_weekday"] = df[col].dt.weekday   # 0=Monday … 6=Sunday
            print(f"  '{col}' → year, month, day, weekday")

        return df

    def _create_numeric_features(
        self,
        df: pd.DataFrame,
        numeric_columns: list,
        id_columns: list,
    ) -> pd.DataFrame:
        """
        For each non-ID numeric column create:
          • <col>_log  – log(1 + x) to compress right-skewed distributions
          • <col>_bin  – quantile bins (5 equal-frequency buckets)
        """

        print("\n── Step 2: Numeric Features ─────────────────────────────")

        for col in numeric_columns:
            if col in id_columns:
                continue   # never transform ID columns

            # Log-transform: np.log1p handles zeros safely (log(1+0) = 0)
            df[f"{col}_log"] = np.log1p(df[col].clip(lower=0))

            # Quantile binning: split into 5 equal-frequency buckets
            # duplicates='drop' prevents errors when a value appears many times
            df[f"{col}_bin"] = pd.qcut(df[col], q=5, duplicates="drop")

            print(f"  '{col}' → _log, _bin")

        return df

    def _create_categorical_features(
        self,
        df: pd.DataFrame,
        categorical_columns: list,
        id_columns: list,
    ) -> pd.DataFrame:
        """
        For each non-ID categorical column create:
          • <col>_freq  – how many times each category appears in the dataset
                          (frequency encoding; rarer categories get lower values)
        """

        print("\n── Step 3: Categorical Features ─────────────────────────")

        for col in categorical_columns:
            if col in id_columns:
                continue   # never transform ID columns

            # Map each value to its count in the column
            value_counts = df[col].value_counts()
            df[f"{col}_freq"] = df[col].map(value_counts)

            print(f"  '{col}' → _freq  ({df[col].nunique()} unique values)")

        return df

    def _create_interaction_features(
        self,
        df: pd.DataFrame,
        numeric_columns: list,
        id_columns: list,
    ) -> pd.DataFrame:
        """
        Multiply the first two non-ID numeric columns together to create an
        interaction term.  Interaction terms can capture non-linear effects
        that single columns miss.
        """

        print("\n── Step 4: Interaction Features ─────────────────────────")

        # Filter out ID columns before picking interaction pairs
        eligible_columns = [col for col in numeric_columns if col not in id_columns]

        if len(eligible_columns) >= 2:
            # Only create interactions for the first two eligible columns
            for i in range(min(2, len(eligible_columns) - 1)):
                col_a = eligible_columns[i]
                col_b = eligible_columns[i + 1]

                interaction_name = f"{col_a}_x_{col_b}"
                df[interaction_name] = df[col_a] * df[col_b]

                print(f"  Created: '{interaction_name}'  ({col_a} × {col_b})")
        else:
            print("  Not enough eligible numeric columns for interaction features")

        return df

    def _convert_intervals_to_strings(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert any column that contains pandas Interval objects into plain
        strings before writing to PostgreSQL.

        WHY THIS IS NEEDED
        ------------------
        pd.qcut() produces a CategoricalDtype whose categories are Interval
        objects, e.g. Interval(6.0, 8.0, closed='right').
        psycopg2 (the PostgreSQL driver) does not know how to store this type
        and raises:
            ProgrammingError: can't adapt type 'pandas._libs.interval.Interval'

        The fix is to convert those Interval values to their string
        representation before the INSERT, e.g. "(6.0, 8.0]".
        The original df (returned to the caller) is left untouched — we work
        on a copy so downstream code can still use the Interval dtype if needed.

        Parameters
        ----------
        df : pd.DataFrame
            The feature DataFrame that may contain _bin columns.

        Returns
        -------
        pd.DataFrame
            A copy of df where every Interval column has been cast to str.
        """

        df_copy = df.copy()

        for col in df_copy.columns:
            # CategoricalDtype with Interval categories is the pd.qcut() output
            if hasattr(df_copy[col], "cat") and hasattr(df_copy[col].cat.categories, "left"):
                # It IS an interval-category column → convert to string
                df_copy[col] = df_copy[col].astype(str)
                print(f"  Converted Interval column to string for DB: '{col}'")

        return df_copy