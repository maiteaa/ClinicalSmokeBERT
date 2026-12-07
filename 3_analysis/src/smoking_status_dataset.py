import pandas as pd
import os
import re
import json
import numpy as np
import snowflake.connector
from snowflake.connector.pandas_tools import write_pandas

# custom module
import src.db_connection as db

# Data Loading
def load_data(config, load_step=None, connection= None):
    """
    Load data from CSV, database, snowflake based on the I/O mode specified in the config.
    Standardizes column names to uppercase and clean invalid entries.

    Args:
        config (dict): Configuration dictionary containing I/O settings and paths/connection info.

    Returns:
        tuple: 
            df (pd.DataFrame): Cleaned DataFrame.
            connection: Database connection object (None if csv).
    """

    if config["io_mode"] == "csv":

        # load csv into DataFrame
        df = pd.read_csv(config["input_csv"])   

    else:
        # load data from SQL Server or Snowflake
        # extract query from the main config
        db_config= config["db_config"]
        if load_step == "structured":
            query= db_config["input_structured_query"]
        elif load_step == "free_text":
            query= db_config["input_free_text_query"]
        elif load_step == "free_text_other":          
            query= db_config["input_free_text_other_query"]
        elif load_step == "cleaned":          
            query= db_config["input_cleaned_query"]
        elif load_step == "combined_demo":
            query= db_config["input_combined_demo_query"]
        elif load_step == "combined_epi":
            query= db_config["input_combined_epi_query"]
        elif load_step == "combined_emergency":
            query= db_config["input_combined_emergency_query"]
        elif load_step == "combined_admission_type":
            query= db_config["input_combined_admission_type_query"]
        elif load_step == "prevalence_statistical_analysis":
            query= db_config["input_prevalence_statistical_analysis_query"]
        else: 
            print("...Error, input query unknown- check load step...")

        # establish DB connection
        connection= db.get_database_connection(config, connection)

        if config["io_mode"] == "snowflake":
            # use a snowflake cursor to execute the query and fetch results
            cs = connection.cursor()
            cs.execute(query)
            data = cs.fetchall()
            # create dataframe with lowercase column names from description metadata
            df = pd.DataFrame(data,columns =[item[0].lower() for item in cs.description])
        else:
            # use pandas read_sql for standard SQL databases
            df = pd.read_sql(query, connection) 

    print(f"Input Data {load_step} loaded")

    return df, connection




# Result - Data Save to File
def save_predictions(df, config, save_step=None, connection=None, save_mode="overwrite"):
    """
    Save the final predictions DataFrame to a CSV file, snowflake table, or a database table, 
    depending on the configured I/O mode.

    Args:
        df (pd.DataFrame): Final DataFrame with predictions.
        config (dict): Configuration dictionary with I/O mode and paths.
        connection (object, optional): Existing database connection (if any).
        save_mode (string): "overwrite" or "append"
    """
    if config["io_mode"] == "csv":
        # save DataFrame to CSV file
        df.to_csv(config["output_csv"]) 
        print(f"Output saved to: {config['output_csv']}")
    
    else:
        db_config = config["db_config"]
        # establish or reuse database connection
        connection = db.get_database_connection(config, connection)
        cursor = connection.cursor()

        if save_step == "cleaned":
            output_table= db_config["output_table_preprocess_free_text"]
        elif save_step == "combined":
            output_table= db_config["output_table_combined"]
        elif save_step == "combined_operational":
            output_table= db_config["output_table_combined_operational"] 
        else:
            print("...Error, output query unknown- check save step...")

        if config["io_mode"] == "snowflake":
            
            # set active database and schema context
            cursor.execute(f"USE DATABASE {db_config['database']}")
            cursor.execute(f"USE SCHEMA {db_config['schema']}")

            #  Make all column names uppercase
            df_output= df.copy()
            df_output.columns = [col.upper() for col in df_output.columns]
            
            if save_mode == "overwrite":
                # upload data using write_pandas with table auto-creation and overwrite data
                write_pandas(connection, df_output, output_table.upper(), auto_create_table=True, overwrite=True)
            elif save_mode == "append":
                # upload data using write_pandas with table auto-creation and append data
                write_pandas(connection, df_output, output_table.upper(), auto_create_table=True, overwrite=False)
            else:
                print("Argument save_mode is not correct. Please specify as 'overwrite' or 'append'")


        else:
            # use SQL Server using pyodbc
            # get column names
            cols = df.columns.tolist()
            # format as comma-separated string
            col_str = ", ".join(cols)
            # create placeholders for SQL
            placeholders = ", ".join(["?"] * len(cols))
            # build the insert query
            insert_query = f"INSERT INTO {output_table} ({col_str}) VALUES ({placeholders})"

            # insert each row individually
            for _, row in df.iterrows():
                # execute the insert statement with values from the current row as a tuple
                cursor.execute(insert_query, tuple(row[col] for col in cols))

            connection.commit() # commit db operation
        
        print(f"Output saved to database: {output_table}")
