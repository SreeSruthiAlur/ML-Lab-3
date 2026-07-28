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

if __name__ == "__main__":
    print("--- LABEL ENCODING ---")
    # Test Label Encoding on 'Education' column
    encoded_education, edu_map = custom_label_encode(df_campaign['Education'])
    print("Generated Category-to-Integer Mapping for Education:")
    for category, label in edu_map.items():
        print(f"  {category} -> {label}")
    
    print("\nFirst 5 rows of original vs encoded Education:")
    print(pd.DataFrame({
        'Original_Education': df_campaign['Education'].head(5),
        'Encoded_Label': encoded_education.head(5)
    }))
    
    print("\n--- ONE-HOT ENCODING ---")
    # Test One-Hot Encoding on categorical columns
    categorical_cols = ['Education', 'Marital_Status']
    df_one_hot = custom_one_hot_encode(df_campaign, categorical_cols)
    
    # Extract only the newly generated dummy column names to verify
    new_dummy_cols = [col for col in df_one_hot.columns if 'Education_' in col or 'Marital_Status_' in col]
    print(f"Total new One-Hot Encoded columns generated: {len(new_dummy_cols)}")
    print("Sample of newly generated binary columns (first 3 rows):")
    print(df_one_hot[new_dummy_cols[:5]].head(3))
