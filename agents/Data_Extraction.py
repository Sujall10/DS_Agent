# =============================================================================
# Data_Extraction.py
# PURPOSE : Pull raw tables out of PostgreSQL and return them as DataFrames.
#           Two helpers are provided:
#             • get_table()      – fetch ONE table by name
#             • get_all_tables() – fetch ALL eight standard Olist tables at once
# =============================================================================

import pandas as pd
from DataBase.db_connection import get_engine


class DataExtractionAgent:
    """
    Handles reading data from the PostgreSQL database into pandas DataFrames.
    """

    def __init__(self):
        # Establish a connection to the PostgreSQL database
        self.engine = get_engine()

    # ------------------------------------------------------------------
    # FETCH A SINGLE TABLE
    # ------------------------------------------------------------------

    def get_table(self, table_name: str) -> pd.DataFrame:
        """
        Load every row and column from one database table.

        Parameters
        ----------
        table_name : str
            Name of the table exactly as it exists in PostgreSQL.

        Returns
        -------
        pd.DataFrame
            All rows from that table.
        """

        print(f" Extracting table: {table_name} ...")

        query = f"SELECT * FROM {table_name}"
        df = pd.read_sql(query, self.engine)

        print(f" Loaded '{table_name}'  →  {df.shape[0]:,} rows, {df.shape[1]} columns")

        return df

    # ------------------------------------------------------------------
    # FETCH ALL STANDARD TABLES AT ONCE
    # ------------------------------------------------------------------

    def get_all_tables(self) -> dict:
        """
        Load all eight Olist tables and return them in a dictionary.

        Returns
        -------
        dict[str, pd.DataFrame]
            Keys are table names, values are the corresponding DataFrames.
            Example:  data["orders"]  →  the orders DataFrame
        """

        # Complete list of tables created by schema.sql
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

        all_data = {}

        for table_name in tables:
            all_data[table_name] = self.get_table(table_name)

        return all_data
