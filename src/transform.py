import pandas as pd
import numpy as np

def transform_data(df):
    df["TotalCharges"] = df["TotalCharges"].replace(" ", np.nan)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"])
    df = df.dropna()

    return df