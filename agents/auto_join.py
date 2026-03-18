# =============================================================================
# auto_join.py
# PURPOSE : Join five database tables (orders, customers, payments, reviews,
#           order_items) into one wide "master table" that is easy to use for
#           EDA, feature engineering, and model training.
#           Result is saved both to CSV and returned as a DataFrame.
# =============================================================================

import pandas as pd
from DataBase.db_connection import get_engine


class AutoJoinAgent:
    """
    Responsible for combining all relevant Olist tables into a single,
    flat master DataFrame.
    """

    def __init__(self):
        # Establish a connection to the PostgreSQL database
        self.engine = get_engine()

    # ------------------------------------------------------------------
    # PUBLIC METHOD
    # ------------------------------------------------------------------

    def build_master_table(self):
        """
        Run a SQL query that LEFT JOINs orders with customers, payments,
        reviews, and order_items.  Aggregations (COUNT, SUM, AVG) collapse
        multiple items per order into one row.

        Returns
        -------
        pd.DataFrame
            One row per order with all key columns combined.
        """

        print("\n🔗 Building Master Table...\n")

        # ------------------------------------------------------------------
        # SQL QUERY
        # Each LEFT JOIN keeps all orders even if the related table has no
        # matching row (e.g. an order with no review still appears).
        # EXTRACT(DAY ...) converts a timestamp difference to a plain number.
        # ------------------------------------------------------------------
        query = """
            SELECT
                o.order_id,
                o.customer_id,
                o.order_status,

                -- How many calendar days from purchase to delivery
                EXTRACT(
                    DAY FROM (
                        CAST(o.order_delivered_customer_date AS TIMESTAMP)
                        -
                        CAST(o.order_purchase_timestamp      AS TIMESTAMP)
                    )
                ) AS delivery_days,

                p.payment_value,
                p.payment_installments,

                r.review_score,

                c.customer_state,

                -- Aggregated order-item stats (one order can have many items)
                COUNT(oi.product_id)    AS total_items,
                SUM(oi.price)           AS total_price,
                AVG(oi.freight_value)   AS avg_freight

            FROM orders o

            LEFT JOIN customers     c  ON o.customer_id = c.customer_id
            LEFT JOIN order_payments p  ON o.order_id   = p.order_id
            LEFT JOIN order_reviews  r  ON o.order_id   = r.order_id
            LEFT JOIN order_items    oi ON o.order_id   = oi.order_id

            -- GROUP BY is needed because of the COUNT / SUM / AVG aggregations.
            -- Every non-aggregated column must appear here.
            GROUP BY
                o.order_id,
                o.customer_id,
                o.order_status,
                o.order_delivered_customer_date,
                o.order_purchase_timestamp,
                p.payment_value,
                p.payment_installments,
                r.review_score,
                c.customer_state
        """

        # Execute the query and load results into a DataFrame
        master_df = pd.read_sql(query, self.engine)

        # Save to CSV for quick offline access
        master_df.to_csv("Datas/master_table.csv", index=False)

        print(" Master table created")
        print(f" Shape: {master_df.shape}  →  rows={master_df.shape[0]:,}, cols={master_df.shape[1]}")

        return master_df
