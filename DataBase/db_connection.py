# =============================================================================
# db_connection.py
# PURPOSE : Create and return a SQLAlchemy database engine using credentials
#           stored in a .env file.  Every other module imports get_engine()
#           from here to talk to PostgreSQL.
# =============================================================================

import os
from sqlalchemy import create_engine
from dotenv import load_dotenv

# Load variables from the .env file into the environment
load_dotenv()

# Read each credential from environment variables
DB_USER = os.getenv("DB_USER")       # e.g. "postgres"
DB_PASS = os.getenv("DB_PASSWORD")   # e.g. "secret"
DB_HOST = os.getenv("DB_HOST")       # e.g. "localhost"
DB_PORT = os.getenv("DB_PORT")       # e.g. "5432"
DB_NAME = os.getenv("DB_NAME")       # e.g. "ecommerce"


def get_engine():
    """
    Build a PostgreSQL connection engine using credentials from .env.

    Returns
    -------
    sqlalchemy.Engine
        A reusable database engine object.
    """

    # Compose the connection URL and create the engine
    connection_url = f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    engine = create_engine(connection_url)

    return engine
