import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

excel_filepath = "C:/Users/Sree Sruthi Alur/Desktop/Semester 5/Machine Learning/Lab/Lab 3/Lab Session Data (1).xlsx"
df_campaign = pd.read_excel(excel_filepath, sheet_name='marketing_campaign')
df_campaign['Income'] = df_campaign['Income'].fillna(df_campaign['Income'].median())

def custom_label_encode(series):
    unique_categories = sorted(series.dropna().unique())
    label_mapping = {val: idx for idx, val in enumerate(unique_categories)}
    encoded_series = series.map(label_mapping)
    return encoded_series, label_mapping
def custom_one_hot_encode(df, columns):
    df_encoded = df.copy()
    for col in columns:
        unique_categories = sorted(df_encoded[col].dropna().unique())
        for val in unique_categories:
            dummy_col_name = f"{col}_{val}"
            df_encoded[dummy_col_name] = (df_encoded[col] == val).astype(int)
        df_encoded = df_encoded.drop(columns=[col])
    return df_encoded

categorical_features = ['Education', 'Marital_Status']
print(f"Original Dimensions: {df_campaign.shape[0]} rows, {df_campaign.shape[1]} columns")

# Apply Label Encoding
df_label_enc = df_campaign.copy()
for cat_col in categorical_features:
    df_label_enc[cat_col], _ = custom_label_encode(df_label_enc[cat_col])
print(f"Dimensions after Label Encoding: {df_label_enc.shape[1]} columns")

# Apply One-Hot Encoding
df_ohe = custom_one_hot_encode(df_campaign, categorical_features)
print(f"Dimensions after One-Hot Encoding: {df_ohe.shape[1]} columns")
print(f"Dimensionality Change: +{df_ohe.shape[1] - df_campaign.shape[1]} columns")