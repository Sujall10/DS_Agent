-- =============================================================================
-- schema.sql
-- PURPOSE : Define every table that the Olist e-commerce dataset needs.
--           Run this file ONCE against your PostgreSQL database BEFORE
--           loading any data with injest_data.py.
-- =============================================================================


-- -----------------------------------------------------------------------------
-- CUSTOMERS
-- One row per unique customer address used in an order.
-- -----------------------------------------------------------------------------
CREATE TABLE customers (
    customer_id             TEXT PRIMARY KEY,   -- unique ID for this order-address combo
    customer_unique_id      TEXT,               -- true unique customer identity
    customer_zip_code_prefix INT,
    customer_city           TEXT,
    customer_state          TEXT
);


-- -----------------------------------------------------------------------------
-- ORDERS
-- One row per order placed on the platform.
-- -----------------------------------------------------------------------------
CREATE TABLE orders (
    order_id                        TEXT PRIMARY KEY,
    customer_id                     TEXT,
    order_status                    TEXT,       -- e.g. delivered, shipped, cancelled
    order_purchase_timestamp        TIMESTAMP,  -- when the customer clicked "buy"
    order_approved_at               TIMESTAMP,  -- when payment was approved
    order_delivered_carrier_date    TIMESTAMP,  -- when handed to the carrier
    order_delivered_customer_date   TIMESTAMP,  -- when the customer received it
    order_estimated_delivery_date   TIMESTAMP   -- estimated delivery date shown at purchase
);


-- -----------------------------------------------------------------------------
-- ORDER ITEMS
-- One row per product line within an order (an order can have many items).
-- -----------------------------------------------------------------------------
CREATE TABLE order_items (
    order_id            TEXT,
    order_item_id       INT,        -- position of this item within the order (1, 2, 3 …)
    product_id          TEXT,
    seller_id           TEXT,
    shipping_limit_date TIMESTAMP,  -- deadline for the seller to hand off to carrier
    price               FLOAT,      -- item price (BRL)
    freight_value       FLOAT       -- shipping cost for this item (BRL)
);


-- -----------------------------------------------------------------------------
-- ORDER PAYMENTS
-- One row per payment method used. An order can be split across multiple methods.
-- -----------------------------------------------------------------------------
CREATE TABLE order_payments (
    order_id             TEXT,
    payment_sequential   INT,    -- 1 = first payment method, 2 = second, …
    payment_type         TEXT,   -- e.g. credit_card, boleto, voucher
    payment_installments INT,    -- number of monthly instalments chosen
    payment_value        FLOAT   -- amount paid via this payment method (BRL)
);


-- -----------------------------------------------------------------------------
-- ORDER REVIEWS
-- One row per review left by a customer after delivery.
-- -----------------------------------------------------------------------------
CREATE TABLE order_reviews (
    review_id               TEXT,
    order_id                TEXT,
    review_score            INT,        -- 1 (worst) to 5 (best)
    review_comment_title    TEXT,
    review_comment_message  TEXT,
    review_creation_date    TIMESTAMP,  -- when the review form was sent to the customer
    review_answer_timestamp TIMESTAMP   -- when the customer submitted the review
);


-- -----------------------------------------------------------------------------
-- PRODUCTS
-- One row per product listed on the platform.
-- -----------------------------------------------------------------------------
CREATE TABLE products (
    product_id                  TEXT PRIMARY KEY,
    product_category_name       TEXT,
    product_name_length         INT,    -- number of characters in the product name
    product_description_length  INT,    -- number of characters in the description
    product_photos_qty          INT,    -- number of product photos
    product_weight_g            FLOAT,  -- weight in grams
    product_length_cm           FLOAT,
    product_height_cm           FLOAT,
    product_width_cm            FLOAT
);


-- -----------------------------------------------------------------------------
-- SELLERS
-- One row per registered seller.
-- -----------------------------------------------------------------------------
CREATE TABLE sellers (
    seller_id               TEXT PRIMARY KEY,
    seller_zip_code_prefix  INT,
    seller_city             TEXT,
    seller_state            TEXT
);


-- -----------------------------------------------------------------------------
-- GEOLOCATION
-- Maps Brazilian zip-code prefixes to latitude / longitude coordinates.
-- -----------------------------------------------------------------------------
CREATE TABLE geolocation (
    geolocation_zip_code_prefix INT,
    geolocation_lat             FLOAT,
    geolocation_lng             FLOAT,
    geolocation_city            TEXT,
    geolocation_state           TEXT
);


-- -----------------------------------------------------------------------------
-- CATEGORY TRANSLATION
-- Maps Portuguese category names to their English equivalents.
-- -----------------------------------------------------------------------------
CREATE TABLE category_translation (
    product_category_name         TEXT,   -- original Portuguese name
    product_category_name_english TEXT    -- translated English name
);
