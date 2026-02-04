import pandas as pd
import numpy as np

def add_features(df):
    """
    Adds engineered features to dataframe
    """
    df = df.copy()
    
    df["balance_to_salary"] = df["balance"] / (df["estimated_salary"] + 1)
    df["is_zero_balance"] = (df["balance"] == 0).astype(int)
    df["products_per_tenure"] = df["products_number"] / (df["tenure"] + 1)
    df["age_per_tenure"] = df["age"] / (df["tenure"] + 1)
    df["senior"] = (df["age"] > 60).astype(int)
    df["high_balance"] = (df["balance"] > 100000).astype(int)
    
    return df
