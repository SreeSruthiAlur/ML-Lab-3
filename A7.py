import numpy as np
import pandas as pd

excel_filepath = "C:/Users/Sree Sruthi Alur/Desktop/Semester 5/Machine Learning/Lab/Lab 3/Lab Session Data (1).xlsx"
df_campaign = pd.read_excel(excel_filepath, sheet_name='marketing_campaign')
df_campaign['Income'] = df_campaign['Income'].fillna(df_campaign['Income'].median())

def calculate_dot_product(vec_a, vec_b):
    return np.sum(vec_a * vec_b)
def calculate_euclidean_norm(vec):
    return np.sqrt(np.sum(vec ** 2))

if __name__ == "__main__":
    print("--- EXTRACTING  NUMERICAL FEATURE VECTORS ---")
    
    numeric_cols = [
        'Year_Birth', 'Income', 'Kidhome', 'Teenhome', 'Recency', 
        'MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 
        'MntSweetProducts', 'MntGoldProds', 'NumDealsPurchases', 
        'NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases', 
        'NumWebVisitsMonth'
    ]
    # Convert numerical columns to a  matrix
    numeric_matrix = df_campaign[numeric_cols].values
    vector_a = numeric_matrix[0]
    vector_b = numeric_matrix[1]
    
    print(f"Vector A (Customer ID {df_campaign.iloc[0]['ID']}): {len(vector_a)} continuous features")
    print(f"Vector B (Customer ID {df_campaign.iloc[1]['ID']}): {len(vector_b)} continuous features\n")
    
    print("--- DOT PRODUCT COMPARISON ---")
    # Calculate using your custom function
    dot_custom = calculate_dot_product(vector_a, vector_b)
    # Calculate using standard NumPy library function
    dot_numpy = np.dot(vector_a, vector_b)
    dot_diff = abs(dot_custom - dot_numpy)
    
    print(f"Custom Dot Product : {dot_custom:<18.4f}")
    print(f"NumPy Dot Product  : {dot_numpy:<18.4f}")
    print(f"Absolute Difference: {dot_diff:.4e}\n")
    
    print("--- EUCLIDEAN NORM (VECTOR LENGTH) COMPARISON ---")
    # Calculate norms for Vector A
    norm_a_custom = calculate_euclidean_norm(vector_a)
    norm_a_numpy = np.linalg.norm(vector_a)
    norm_a_diff = abs(norm_a_custom - norm_a_numpy)
    
    # Calculate norms for Vector B
    norm_b_custom = calculate_euclidean_norm(vector_b)
    norm_b_numpy = np.linalg.norm(vector_b)
    norm_b_diff = abs(norm_b_custom - norm_b_numpy)
    
    print(f"Vector A Length -> Custom: {norm_a_custom:<12.4f} | NumPy: {norm_a_numpy:<12.4f} | Diff: {norm_a_diff:.4e}")
    print(f"Vector B Length -> Custom: {norm_b_custom:<12.4f} | NumPy: {norm_b_numpy:<12.4f} | Diff: {norm_b_diff:.4e}")
    
    