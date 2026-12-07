import pandas as pd
import os
import re
import json
import numpy as np
import snowflake.connector
from snowflake.connector.pandas_tools import write_pandas

# Database Connection
def get_database_connection(config, existing_connection=None):
    """
    Establish a connection to either SQL Server (via pyodbc) or Snowflake (via snowflake.connector),
    depending on the 'io_mode' specified in the config. Reuses an existing connection if it is active.

    Args:
        config (dict): Configuration dictionary with I/O settings and DB credentials.
        existing_connection: Existing connection object to reuse if active (default: None).

    Returns:
        An active database connection object.
    """
    # extract input/output mode from the main config
    io_mode = config["io_mode"]

    # if an active connection is provided, reuse it
    if is_connection_active(existing_connection, io_mode):
        return existing_connection

    # extract precise db configuration details from the main config
    db_config = config["db_config"]

    # handle SQL Server connection using pyodbc
    if io_mode == "database":

        # build connection string
        connection_string = (
            f"DRIVER={{SQL Server}};"
            f"SERVER={db_config['server']};"
            f"DATABASE={db_config['database']};"
            f"UID={db_config['username']};"
            f"PWD={db_config['password']}"
        )

        # establish and return new pyodbc SQL Server connection
        return pyodbc.connect(connection_string)

    # handle Snowflake connection using snowflake.connector
    else:
        # build, establish, and return the snowflake connection
        return snowflake.connector.connect(
            user= db_config["user"],
            account= db_config["account"],
            warehouse= db_config["warehouse"],
            role= db_config["role"],
            authenticator='externalbrowser'
        )


# Check for active connection
def is_connection_active(connection, io_mode):
    """
    Checks if a given database connection is still active by executing a simple query.
    
    Args:
        connection: The database connection object to check.
        io_mode (str): The I/O mode ('database' or 'snowflake').

    Returns:
        bool: True if the connection is active, False otherwise.
    """
    if connection is None:
        # if no connection object is provided, it's not active
        return False
    try:
        # execute a simple query
        cursor = connection.cursor()
        cursor.execute("SELECT 1")

        # connection is valid
        return True
    except Exception as e: # Catch any exception indicating a broken connection
        return False