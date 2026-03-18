# =============================================================================
# Decision_engine.py
# PURPOSE : Automatically scan a DataFrame and decide which columns make
#           good machine-learning targets, and whether each one is a
#           classification or regression problem.
#
#           Rules used to classify each column
#           ────────────────────────────────────
#           • Skip columns where every value is unique (likely an ID)
#           • Skip known ID/key column names (order_id, customer_id, etc.)
#           • Skip engineered columns (_log, _bin, _freq, _x_) — these are
#             derived from real columns and should never be targets themselves
#           • Skip columns with more than 40 % missing values
#           • 'review_score'        → always classification  (Satisfaction)
#           • 'payment_value'       → always regression      (Revenue)
#           • column name contains 'delivery' → regression   (Delivery)
#           • < 10 unique values    → classification         (Generic)
#           • > 50 unique values    → regression             (Generic)
# =============================================================================

import pandas as pd


class DecisionEngine:
    """
    Inspects a DataFrame and returns a list of suitable ML target columns,
    along with the problem type and a short business label for each.
    """

    # Column name suffixes that mark engineered features — never valid targets
    ENGINEERED_SUFFIXES = ("_log", "_bin", "_freq")

    # Column name substrings that mark interaction features — never valid targets
    INTERACTION_MARKER = "_x_"

    # Exact column names that are IDs / keys — never valid targets
    ID_COLUMN_NAMES = {
        "order_id", "customer_id", "customer_unique_id",
        "product_id", "seller_id", "review_id",
        "order_item_id", "payment_sequential",
    }

    def __init__(self):
        pass

    # ------------------------------------------------------------------
    # PUBLIC METHOD
    # ------------------------------------------------------------------

    def get_all_targets(self, df: pd.DataFrame) -> list:
        """
        Scan every column and return those that are good ML targets.

        Parameters
        ----------
        df : pd.DataFrame
            The DataFrame to inspect (typically the cleaned master table).

        Returns
        -------
        list of tuples  →  (column_name, problem_type, business_label)
            • problem_type    : "classification"  or  "regression"
            • business_label  : "Satisfaction", "Revenue", "Delivery", "Generic"
        """

        print("\n Detecting all possible ML targets...\n")

        targets = []

        for col in df.columns:

            # ── FILTER 1: Skip exact ID column names ──────────────────
            # These are primary/foreign keys — they carry no predictive signal.
            if col in self.ID_COLUMN_NAMES:
                continue

            # ── FILTER 2: Skip engineered / derived columns ───────────
            # _log, _bin, _freq columns were created FROM the real columns.
            # Predicting a log-transform of a value is meaningless as a goal.
            # _x_ columns are interaction terms — also derived, not original.
            if col.endswith(self.ENGINEERED_SUFFIXES) or self.INTERACTION_MARKER in col:
                continue

            # ── FILTER 3: Skip columns where every value is unique ────
            # When nunique == len(df) the column is effectively a row ID
            # even if its name isn't in ID_COLUMN_NAMES.
            if df[col].nunique() == len(df):
                continue

            # ── FILTER 4: Skip columns with only 1 unique value ────────
            # IQR capping can collapse a column to a constant value
            # (e.g. total_items capped to [1.0, 1.0] means every row = 1).
            # A constant column cannot be predicted -- there is nothing to
            # learn. Any model trained on it gets trivial 1.0 accuracy.
            if df[col].nunique() < 2:
                print(f"  Skipping '{col}' -- only 1 unique value, nothing to predict")
                continue

            # ── FILTER 5: Skip columns that are mostly empty ──────────
            # If more than 40 % of values are missing the column is
            # unreliable as a training target.
            if df[col].isnull().mean() > 0.4:
                continue

            num_unique = df[col].nunique()

            # ── RULE 1: Review score → classify customer satisfaction ─
            if col == "review_score":
                targets.append((col, "classification", "Satisfaction"))

            # ── RULE 2: Payment value → predict order revenue ─────────
            elif col == "payment_value":
                targets.append((col, "regression", "Revenue"))

            # ── RULE 3: Any delivery-related column → predict timing ──
            elif "delivery" in col:
                targets.append((col, "regression", "Delivery"))

            # ── RULE 4: Few unique values → treat as categories ───────
            elif num_unique < 10:
                targets.append((col, "classification", "Generic"))

            # ── RULE 5: Many unique values → treat as continuous ──────
            elif num_unique > 50:
                targets.append((col, "regression", "Generic"))

        # Pretty-print what was found
        print(f"  Found {len(targets)} potential target(s):\n")
        for col_name, problem_type, label in targets:
            print(f"    • {col_name:<30} {problem_type:<20} [{label}]")

        return targets