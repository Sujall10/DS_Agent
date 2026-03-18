# =============================================================================
# Cleaning_Data.py
# PURPOSE : Take the raw master CSV, fix data quality issues, and return a
#           clean DataFrame that is ready for feature engineering or modelling.
#
#           Steps performed (in order)
#           ─────────────────────────
#           1. Remove duplicate rows
#           2. Fill missing values  (mean for numbers, mode for text)
#           3. Detect ID columns so they are excluded from outlier handling
#           4. Cap outliers using the IQR (inter-quartile range) method
#           5. Save cleaned CSV to  Datas/processed/cleaned_data.csv
#           6. Write cleaned DataFrame to PostgreSQL as 'cleaned_customer_features'
# =============================================================================

import os
import pandas as pd
import numpy as np
from DataBase.db_connection import get_engine


class CleaningAgent:
    """
    Cleans a CSV file and persists the result both to disk and to the database.
    """

    def __init__(self):
        # Establish a connection to the PostgreSQL database
        self.engine = get_engine()

    # ------------------------------------------------------------------
    # PUBLIC METHOD
    # ------------------------------------------------------------------

    def clean_data(self, file_path: str) -> pd.DataFrame:
        """
        Run the full cleaning pipeline on a CSV file.

        Parameters
        ----------
        file_path : str
            Path to the input CSV (typically Datas/master_table.csv).

        Returns
        -------
        pd.DataFrame
            The cleaned DataFrame.
        """

        print("\n Starting Data Cleaning...\n")

        df = pd.read_csv(file_path)
        print(f"Original shape: {df.shape[0]:,} rows  ×  {df.shape[1]} columns")

        # ── STEP 1 : REMOVE DUPLICATE ROWS ───────────────────────────
        self._remove_duplicates(df)

        # ── STEP 2 : FILL MISSING VALUES ─────────────────────────────
        df = self._fill_missing_values(df)

        # ── STEP 3 : DETECT ID COLUMNS (exclude from numeric ops) ────
        id_columns = self._detect_id_columns(df)

        # ── STEP 4 : CAP OUTLIERS USING IQR ──────────────────────────
        df = self._cap_outliers(df, id_columns)

        # ── STEP 5 : SAVE CLEANED CSV ─────────────────────────────────
        os.makedirs("Datas/processed", exist_ok=True)
        csv_output_path = "Datas/processed/cleaned_data.csv"
        df.to_csv(csv_output_path, index=False)
        print(f"\n CSV saved at: {csv_output_path}")

        # ── STEP 6 : SAVE TO POSTGRESQL ───────────────────────────────
        print("\n Saving cleaned data to PostgreSQL...")
        df.to_sql(
            "cleaned_customer_features",
            self.engine,
            if_exists="replace",   # overwrite the table if it already exists
            index=False,
        )
        print(" Saved to database as table 'cleaned_customer_features'")

        # ── SUMMARY ───────────────────────────────────────────────────
        print("\n Cleaning complete!")
        print(f"Final shape: {df.shape[0]:,} rows  ×  {df.shape[1]} columns")

        return df

    # ------------------------------------------------------------------
    # PRIVATE HELPER METHODS
    # ------------------------------------------------------------------

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop exact duplicate rows from the DataFrame."""

        print("\n── Step 1: Remove Duplicates ────────────────────────────")

        num_duplicates = df.duplicated().sum()
        if num_duplicates > 0:
            print(f"  Removing {num_duplicates} duplicate rows")
            df = df.drop_duplicates()
        else:
            print("  No duplicates found")

        return df

    # Columns where mean-fill corrupts class labels — use mode instead
    CLASSIFICATION_COLUMNS = {"review_score", "order_status", "payment_installments"}

    def _fill_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fill missing values column-by-column:
          • Classification columns → fill with MODE (mean would create float labels
                                     like 4.083 that break classifiers)
          • Other numeric columns  → fill with MEAN
          • Text columns           → fill with MODE
        """

        print("\n── Step 2: Handle Missing Values ────────────────────────")

        for col in df.columns:
            num_missing = df[col].isnull().sum()

            if num_missing > 0:

                if col in self.CLASSIFICATION_COLUMNS:
                    # Use mode so class labels stay as clean integers
                    mode_series = df[col].mode()
                    fill_value  = mode_series[0] if not mode_series.empty else 0
                    df[col] = df[col].fillna(fill_value)
                    print(f"  '{col}' → filled {num_missing} gaps with mode ({fill_value})  [classification column]")

                elif df[col].dtype in ["int64", "float64"]:
                    fill_value = df[col].mean()
                    df[col] = df[col].fillna(fill_value)
                    print(f"  '{col}' → filled {num_missing} gaps with mean ({fill_value:.2f})")

                else:
                    mode_series = df[col].mode()
                    fill_value  = mode_series[0] if not mode_series.empty else "Unknown"
                    df[col] = df[col].fillna(fill_value)
                    print(f"  '{col}' → filled {num_missing} gaps with mode ('{fill_value}')")

        return df

    def _detect_id_columns(self, df: pd.DataFrame) -> list:
        """
        Identify columns where every value is unique.
        These are almost certainly ID / key columns and should NOT be
        scaled or clipped like regular features.
        """

        print("\n── Step 3: Detect ID Columns ────────────────────────────")

        id_cols = [col for col in df.columns if df[col].nunique() == len(df)]
        print(f"  Detected ID columns: {id_cols}")

        return id_cols

    def _cap_outliers(self, df: pd.DataFrame, id_columns: list) -> pd.DataFrame:
        """
        Cap (clip) extreme values in numeric columns using the IQR method.
          lower fence = Q1 - 1.5 × IQR
          upper fence = Q3 + 1.5 × IQR
        Values below the lower fence are raised to it; values above the
        upper fence are lowered to it.  ID columns are skipped.
        """

        print("\n── Step 4: Handle Outliers (IQR capping) ────────────────")

        # Only process numeric columns that are NOT IDs
        numeric_columns = df.select_dtypes(include=["int64", "float64"]).columns
        columns_to_check = [col for col in numeric_columns if col not in id_columns]

        for col in columns_to_check:

            Q1  = df[col].quantile(0.25)
            Q3  = df[col].quantile(0.75)
            IQR = Q3 - Q1

            # GUARD: if IQR == 0 the column is already constant (all values identical).
            # Capping to [Q1 - 0, Q3 + 0] = [same value, same value] silently destroys
            # the column — every value becomes the same number, the column has 1 unique
            # value, and Decision Engine skips it as "nothing to predict".
            # Skip capping for these columns instead.
            if IQR == 0:
                print(f"  '{col}': skipped — IQR=0 (column is constant, capping would destroy it)")
                continue

            lower_fence = Q1 - 1.5 * IQR
            upper_fence = Q3 + 1.5 * IQR

            num_outliers = ((df[col] < lower_fence) | (df[col] > upper_fence)).sum()

            if num_outliers > 0:
                print(f"  '{col}': {num_outliers} outliers capped  "
                      f"[{lower_fence:.2f}, {upper_fence:.2f}]")
                df[col] = df[col].clip(lower=lower_fence, upper=upper_fence)

        return df