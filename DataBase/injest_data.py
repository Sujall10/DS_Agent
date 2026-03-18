# =============================================================================
# injest_data.py
# PURPOSE : Read every Olist CSV file from disk and load (insert) each one
#           into its matching PostgreSQL table.
#           Run this script ONCE to populate the database before anything else.
# =============================================================================

import os
import pandas as pd
from db_connection import get_engine

# ------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------

# Folder that contains all the raw CSV files
DATA_PATH = "Datas/Brazilian E-Commerce Public Dataset"

# Mapping: database table name  →  CSV file name
DATASETS = {
    "customers"           : "olist_customers_dataset.csv",
    "orders"              : "olist_orders_dataset.csv",
    "order_items"         : "olist_order_items_dataset.csv",
    "order_payments"      : "olist_order_payments_dataset.csv",
    "order_reviews"       : "olist_order_reviews_dataset.csv",
    "products"            : "olist_products_dataset.csv",
    "sellers"             : "olist_sellers_dataset.csv",
    "geolocation"         : "olist_geolocation_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

# Get a database connection engine
engine = get_engine()


# ------------------------------------------------------------------
# MAIN FUNCTION
# ------------------------------------------------------------------

def ingest():
    """
    Loop through every dataset, load it from CSV, and insert it into
    the corresponding PostgreSQL table.

    - if_exists="append"  → adds rows without dropping existing data
    - chunksize=5000      → inserts 5 000 rows at a time (memory-friendly)
    """

    for table_name, csv_file in DATASETS.items():

        csv_path = os.path.join(DATA_PATH, csv_file)

        print(f"\n Loading  : {csv_file}")
        df = pd.read_csv(csv_path)

        print(f" Inserting into table : {table_name}  ({len(df):,} rows)")
        df.to_sql(
            table_name,
            engine,
            if_exists="append",
            index=False,
            chunksize=5000,
        )

        print(f" Done     : {table_name}")


# ------------------------------------------------------------------
# ENTRY POINT
# ------------------------------------------------------------------

if __name__ == "__main__":
    ingest()
