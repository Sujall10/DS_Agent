# =============================================================================
# EDA.py  (Exploratory Data Analysis)
# PURPOSE : Automatically profile a database table and print a structured
#           report covering shape, missing values, duplicates, correlation,
#           covariance, and actionable smart insights.
#           Two entry points:
#             • analyze_table()      – profile ONE table
#             • analyze_all_tables() – profile all eight standard Olist tables
# =============================================================================

import pandas as pd
from DataBase.db_connection import get_engine


class EDAAgent:
    """
    Reads a table from PostgreSQL and produces a full exploratory report
    printed to the console.
    """

    def __init__(self):
        # Establish a connection to the PostgreSQL database
        self.engine = get_engine()

    # ------------------------------------------------------------------
    # ANALYZE A SINGLE TABLE
    # ------------------------------------------------------------------

    def analyze_table(self, table_name: str) -> pd.DataFrame:
        """
        Run a full EDA report on one database table.

        Steps performed
        ---------------
        1. Load the table from the database.
        2. Report shape and column types.
        3. Check for missing values.
        4. Check for duplicate rows.
        5. Generate smart insights (high missing %, constant columns, etc.).
        6. Compute pairwise correlations between numeric columns.
        7. Compute covariance matrix.
        8. Suggest possible ML target columns.

        Parameters
        ----------
        table_name : str
            Name of the PostgreSQL table to analyze.

        Returns
        -------
        pd.DataFrame
            The raw DataFrame loaded from the table.
        """

        print(f"\n{'='*60}")
        print(f" Analyzing table: {table_name}")
        print(f"{'='*60}\n")

        df = pd.read_sql(f"SELECT * FROM {table_name}", self.engine)

        # ── 1. SHAPE & COLUMN TYPES ────────────────────────────────────
        print(f"Shape: {df.shape[0]:,} rows  ×  {df.shape[1]} columns")

        numeric_columns     = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
        categorical_columns = df.select_dtypes(include=["object"]).columns.tolist()

        print(f"\n Numeric columns     : {numeric_columns}")
        print(f" Categorical columns : {categorical_columns}")

        # ── 2. MISSING VALUES ──────────────────────────────────────────
        print("\n── Missing Value Analysis ──────────────────────────────")

        missing_counts  = df.isnull().sum()
        missing_percent = (missing_counts / len(df)) * 100

        has_missing = False
        for col in df.columns:
            if missing_counts[col] > 0:
                print(f"  {col}: {missing_counts[col]} missing  ({missing_percent[col]:.1f}%)")
                has_missing = True

        if not has_missing:
            print("  No missing values found")

        # ── 3. DUPLICATE ROWS ─────────────────────────────────────────
        print("\n── Duplicate Row Analysis ──────────────────────────────")

        num_duplicates = df.duplicated().sum()
        if num_duplicates > 0:
            print(f"  ⚠  {num_duplicates} duplicate rows found")
        else:
            print("  No duplicate rows found")

        # ── 4. SMART INSIGHTS ─────────────────────────────────────────
        print("\n── Smart Insights ───────────────────────────────────────")

        for col in df.columns:

            # Flag columns with more than 40 % missing values
            if missing_percent[col] > 40:
                print(f"  ⚠  '{col}' has >40% missing → consider dropping this column")

            # Flag columns that carry no information (only one unique value)
            if df[col].nunique() == 1:
                print(f"  ⚠  '{col}' has only one unique value → useless feature, consider dropping")

            # Flag categorical columns with very many distinct values (hard to encode)
            if col in categorical_columns and df[col].nunique() > 50 and "date" not in col:
                print(f"  ⚠  '{col}' has high cardinality ({df[col].nunique()} unique) → encoding needed")

        # ── 5. CORRELATION MATRIX ─────────────────────────────────────
        print("\n── Correlation Analysis (numeric columns) ───────────────")

        if len(numeric_columns) > 1:
            correlation_matrix = df[numeric_columns].corr()

            found_high_corr = False
            for col_a in correlation_matrix.columns:
                for col_b in correlation_matrix.index:
                    if col_a != col_b and abs(correlation_matrix.loc[col_a, col_b]) > 0.8:
                        print(
                            f"  High correlation: {col_a} ↔ {col_b}  "
                            f"(r = {correlation_matrix.loc[col_a, col_b]:.2f})"
                        )
                        found_high_corr = True

            if not found_high_corr:
                print("  No highly correlated pairs found (threshold |r| > 0.80)")
        else:
            print("  Not enough numeric columns for correlation")

        # ── 6. COVARIANCE MATRIX ──────────────────────────────────────
        print("\n── Covariance Analysis (numeric columns) ────────────────")

        if len(numeric_columns) > 1:
            covariance_matrix = df[numeric_columns].cov()
            print(covariance_matrix.head())
        else:
            print("  Not enough numeric columns for covariance")

        # ── 7. TARGET SUGGESTIONS ─────────────────────────────────────
        print("\n── Target Column Suggestions ────────────────────────────")

        for col in numeric_columns:
            unique_count = df[col].nunique()

            if unique_count < 10:
                print(f"  '{col}' has {unique_count} unique values → good candidate for CLASSIFICATION target")
            elif unique_count > 50:
                print(f"  '{col}' has {unique_count} unique values → good candidate for REGRESSION target")

        print("\n Analysis complete\n")

        return df

    # ------------------------------------------------------------------
    # ANALYZE ALL STANDARD TABLES
    # ------------------------------------------------------------------

    def analyze_all_tables(self):
        """
        Run analyze_table() on all eight standard Olist database tables.
        """

        tables = [
            "customers",
            "orders",
            "order_items",
            "order_payments",
            "order_reviews",
            "products",
            "sellers",
            "geolocation",
        ]

        for table_name in tables:
            self.analyze_table(table_name)
