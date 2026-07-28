import numpy as np
import pandas as pd

# 1. Load Data and Impute Missing Values
excel_filepath = "C:/Users/Sree Sruthi Alur/Desktop/Semester 5/Machine Learning/Lab/Lab 3/Lab Session Data (1).xlsx"
df_campaign = pd.read_excel(excel_filepath, sheet_name='marketing_campaign')
df_campaign['Income'] = df_campaign['Income'].fillna(df_campaign['Income'].median())


# =====================================================================
# 2. FUNCTION DEFINITIONS (No print statements inside functions as per Rule 2)
# =====================================================================
def calculate_1d_statistics(data_array):
    """
    Calculates mean, variance, and standard deviation for a 1D numerical array
    using basic algebraic summation without calling inbuilt statistical methods.
    """
    n_samples = len(data_array)
    mean_val = np.sum(data_array) / n_samples
    variance_val = np.sum((data_array - mean_val) ** 2) / n_samples
    std_dev_val = np.sqrt(variance_val)
    return mean_val, variance_val, std_dev_val


def calculate_matrix_statistics(feature_matrix):
    """
    Calculates column-wise mean, variance, and standard deviation vectors for a dataset 
    represented as an (M x N) matrix where columns correspond to features.
    """
    n_rows, n_cols = feature_matrix.shape
    mean_vector = np.zeros(n_cols)
    variance_vector = np.zeros(n_cols)
    std_dev_vector = np.zeros(n_cols)
    
    for feature_idx in range(n_cols):
        col_data = feature_matrix[:, feature_idx]
        col_mean, col_var, col_std = calculate_1d_statistics(col_data)
        
        mean_vector[feature_idx] = col_mean
        variance_vector[feature_idx] = col_var
        std_dev_vector[feature_idx] = col_std
        
    return mean_vector, variance_vector, std_dev_vector


# =====================================================================
# 3. MAIN PROGRAM SECTION (Compare Custom vs NumPy Package Functions)
# =====================================================================
if __name__ == "__main__":
    print("--- A9: EXTRACTING NUMERICAL FEATURE MATRIX ---")
    
    # Define continuous numerical columns for evaluation
    numeric_cols = [
        'Year_Birth', 'Income', 'Kidhome', 'Teenhome', 'Recency', 
        'MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 
        'MntSweetProducts', 'MntGoldProds', 'NumDealsPurchases', 
        'NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases', 
        'NumWebVisitsMonth'
    ]
    
    # Convert numerical dataframe to a 2D NumPy matrix
    numeric_matrix = df_campaign[numeric_cols].values
    print(f"Matrix Dimensions: {numeric_matrix.shape[0]} samples x {numeric_matrix.shape[1]} features\n")
    
    print("--- A9: COMPUTING STATISTICAL VECTORS ---")
    # 1. Calculate using custom modular functions from A8
    mean_custom, var_custom, std_custom = calculate_matrix_statistics(numeric_matrix)
    
    # 2. Calculate using NumPy package functions with axis=0 (collapsing rows vertically across each column)
    mean_numpy = np.mean(numeric_matrix, axis=0)
    std_numpy = np.std(numeric_matrix, axis=0)
    
    # Calculate absolute discrepancies
    mean_diff = np.abs(mean_custom - mean_numpy)
    std_diff = np.abs(std_custom - std_numpy)
    
    print("--- A9: BENCHMARKING CUSTOM vs NUMPY PACKAGE FUNCTIONS ---")
    print(f"{'Feature Name':<20} | {'Mean (Custom)':<13} | {'Mean (NumPy)':<13} | {'Std Dev (Custom)':<16} | {'Std Dev (NumPy)':<16}")
    print("-" * 90)
    
    for i, col_name in enumerate(numeric_cols):
        print(f"{col_name:<20} | {mean_custom[i]:<13.2f} | {mean_numpy[i]:<13.2f} | {std_custom[i]:<16.2f} | {std_numpy[i]:<16.2f}")
        
    print("-" * 90)
    max_mean_err = np.max(mean_diff)
    max_std_err = np.max(std_diff)
    
    print(f"Maximum discrepancy across all 16 feature Means   : {max_mean_err:.4e}")
    print(f"Maximum discrepancy across all 16 feature Std Devs: {max_std_err:.4e}")
    
    if max_mean_err < 1e-10 and max_std_err < 1e-10:
        print("\nSUCCESS: Your custom statistical vectors match NumPy package functions with machine-precision accuracy!")