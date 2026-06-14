# core/cleaner.py
import pandas as pd

def drop_duplicate_rows(df):
    """Removes identical rows from the dataset."""
    return df.drop_duplicates()

def fill_missing_numerical_values(df):
    """Fills empty spaces in numeric columns with the column's average value."""
    numeric_cols = df.select_dtypes(include=['number']).columns
    df_clean = df.copy()
    for col in numeric_cols:
        df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
    return df_clean