import numpy as np
import pandas as pd
from scipy.spatial.distance import minkowski

# 1. Load Data and Clean Missing Values
excel_filepath = "C:/Users/Sree Sruthi Alur/Desktop/Semester 5/Machine Learning/Lab/Lab 3/Lab Session Data (1).xlsx"
df_campaign = pd.read_excel(excel_filepath, sheet_name='marketing_campaign')
df_campaign['Income'] = df_campaign['Income'].fillna(df_campaign['Income'].median())

# 2. Function Definition (No print statements inside function as per Rule 2)
def calculate_minkowski_distance(vec_a, vec_b, p):
    absolute_differences = np.abs(vec_a - vec_b)
    sum_powered_diffs = np.sum(absolute_differences ** p)
    return sum_powered_diffs ** (1.0 / p)

if __name__ == "__main__":
    print("--- NUMERICAL FEATURE VECTORS ---")
    
    # Define continuous numerical columns for distance calculation
    numeric_cols = [
        'Year_Birth', 'Income', 'Kidhome', 'Teenhome', 'Recency', 
        'MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 
        'MntSweetProducts', 'MntGoldProds', 'NumDealsPurchases', 
        'NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases', 
        'NumWebVisitsMonth'
    ]
    
    numeric_matrix = df_campaign[numeric_cols].values
    
    # Select Vector A (Row 0) and Vector B (Row 1)
    vector_a = numeric_matrix[0]
    vector_b = numeric_matrix[1]
    
    print(f"Selected Vector A (Customer ID {df_campaign.iloc[0]['ID']}): {len(vector_a)} numeric features")
    print(f"Selected Vector B (Customer ID {df_campaign.iloc[1]['ID']}): {len(vector_b)} numeric features")
    
    print("\n--- MINKOWSKI DISTANCE FUNCTION ---")
    
    # Test 1: Manhattan Distance (p = 1)
    manhattan_dist = calculate_minkowski_distance(vector_a, vector_b, p=1)
    print(f"Manhattan Distance (p=1): {manhattan_dist:.4f}")
    
    # Test 2: Euclidean Distance (p = 2)
    euclidean_dist = calculate_minkowski_distance(vector_a, vector_b, p=2)
    print(f"Euclidean Distance (p=2): {euclidean_dist:.4f}")
    
    # Test 3: Higher Order Minkowski (p = 3)
    minkowski_p3 = calculate_minkowski_distance(vector_a, vector_b, p=3)
    print(f"Minkowski Distance (p=3): {minkowski_p3:.4f}")
    
    print("\n--- VERIFICATION AGAINST SCIPY PACKAGE ---")
    # Verify your custom function against standard Python scientific library
    scipy_p1 = minkowski(vector_a, vector_b, p=1)
    scipy_p2 = minkowski(vector_a, vector_b, p=2)
    
    print(f"SciPy Manhattan (p=1): {scipy_p1:.4f} | Difference: {abs(manhattan_dist - scipy_p1):.4e}")
    print(f"SciPy Euclidean (p=2): {scipy_p2:.4f} | Difference: {abs(euclidean_dist - scipy_p2):.4e}")