import numpy as np
import pandas as pd
from scipy.spatial.distance import minkowski

excel_filepath = "C:/Users/Sree Sruthi Alur/Desktop/Semester 5/Machine Learning/Lab/Lab 3/Lab Session Data (1).xlsx"
df_campaign = pd.read_excel(excel_filepath, sheet_name='marketing_campaign')
df_campaign['Income'] = df_campaign['Income'].fillna(df_campaign['Income'].median())

# 2. Function Definition (Reused from A4 - No print statements inside function as per Rule 2)
def calculate_minkowski_distance(vec_a, vec_b, p):
    absolute_differences = np.abs(vec_a - vec_b)
    sum_powered_diffs = np.sum(absolute_differences ** p)
    return sum_powered_diffs ** (1.0 / p)

if __name__ == "__main__":
    print("--- EXTRACTING NUMERICAL FEATURE VECTORS ---")
    
    numeric_cols = [
        'Year_Birth', 'Income', 'Kidhome', 'Teenhome', 'Recency', 
        'MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 
        'MntSweetProducts', 'MntGoldProds', 'NumDealsPurchases', 
        'NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases', 
        'NumWebVisitsMonth'
    ]
    numeric_matrix = df_campaign[numeric_cols].values
    vector_a = numeric_matrix[0]
    vector_b = numeric_matrix[1]
    
    print(f"Comparing distance between Customer ID {df_campaign.iloc[0]['ID']} and Customer ID {df_campaign.iloc[1]['ID']}")
    print(f"Vector Dimensionality: {len(vector_a)} continuous features\n")
    
    print("--- CUSTOM FUNCTION vs SCIPY PACKAGE ---")
    print("Order (p) | Custom Distance | SciPy Distance  | Absolute Difference")
    
    p_values = list(range(1, 11))
    max_error = 0.0
    
    # Loop through orders 1 to 10 and compare outputs
    for p_val in p_values:
        # Calculate using your custom function developed in A4
        custom_dist = calculate_minkowski_distance(vector_a, vector_b, p=p_val)
        
        # Calculate using standard library function
        scipy_dist = minkowski(vector_a, vector_b, p=p_val)
        
        # Compute absolute difference between the two implementations
        diff = abs(custom_dist - scipy_dist)
        if diff > max_error:
            max_error = diff
            
        print(f"  p = {p_val:<3} | {custom_dist:<15.4f} | {scipy_dist:<15.4f} | {diff:.4e}")
        
    print(f"Maximum discrepancy across all tests: {max_error:.4e}")