import numpy as np
import pandas as pd

# 1. Load Data and Impute Missing Values
excel_filepath = "C:/Users/Sree Sruthi Alur/Desktop/Semester 5/Machine Learning/Lab/Lab 3/Lab Session Data (1).xlsx"
df_campaign = pd.read_excel(excel_filepath, sheet_name='marketing_campaign')
df_campaign['Income'] = df_campaign['Income'].fillna(df_campaign['Income'].median())


def calculate_1d_statistics(data_array):
    n_samples = len(data_array)
    
    # Calculate Mean: Sum(x) / N
    mean_val = np.sum(data_array) / n_samples
    
    # Calculate Variance: Sum((x - Mean)^2) / N
    variance_val = np.sum((data_array - mean_val) ** 2) / n_samples
    
    # Calculate Standard Deviation: sqrt(Variance)
    std_dev_val = np.sqrt(variance_val)
    
    return mean_val, variance_val, std_dev_val


def calculate_matrix_statistics(feature_matrix):
    n_rows, n_cols = feature_matrix.shape
    mean_vector = np.zeros(n_cols)
    variance_vector = np.zeros(n_cols)
    std_dev_vector = np.zeros(n_cols)
    
    # Iterate through each feature column (axis 0)
    for feature_idx in range(n_cols):
        col_data = feature_matrix[:, feature_idx]
        col_mean, col_var, col_std = calculate_1d_statistics(col_data)
        
        mean_vector[feature_idx] = col_mean
        variance_vector[feature_idx] = col_var
        std_dev_vector[feature_idx] = col_std
        
    return mean_vector, variance_vector, std_dev_vector

if __name__ == "__main__":
    print("--- EXTRACTING NUMERICAL FEATURE MATRIX ---")
    
    numeric_cols = [
        'Year_Birth', 'Income', 'Kidhome', 'Teenhome', 'Recency', 
        'MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 
        'MntSweetProducts', 'MntGoldProds', 'NumDealsPurchases', 
        'NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases', 
        'NumWebVisitsMonth'
    ]
    
    # Convert numerical dataframe to a 2D  matrix
    numeric_matrix = df_campaign[numeric_cols].values
    n_samples, n_features = numeric_matrix.shape
    
    print(f"Dataset Dimensions: {n_samples} customer records across {n_features} numerical features\n")
    
    print("--- DATASET STATISTICS (MEAN, VARIANCE, STD DEV) ---")
    mean_vec, var_vec, std_vec = calculate_matrix_statistics(numeric_matrix)
    
    # Display the results in a formatted table
    print(f"{'Feature Name':<22} | {'Mean':<15} | {'Variance':<18} | {'Standard Deviation':<18}")
    
    for i, col_name in enumerate(numeric_cols):
        print(f"{col_name:<22} | {mean_vec[i]:<15.2f} | {var_vec[i]:<18.2f} | {std_vec[i]:<18.2f}")
    