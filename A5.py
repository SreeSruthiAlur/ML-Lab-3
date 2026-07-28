import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

excel_filepath = "C:/Users/Sree Sruthi Alur/Desktop/Semester 5/Machine Learning/Lab/Lab 3/Lab Session Data (1).xlsx"
df_campaign = pd.read_excel(excel_filepath, sheet_name='marketing_campaign')
df_campaign['Income'] = df_campaign['Income'].fillna(df_campaign['Income'].median())

def calculate_minkowski_distance(vec_a, vec_b, p):
    absolute_differences = np.abs(vec_a - vec_b)
    sum_powered_diffs = np.sum(absolute_differences ** p)
    return sum_powered_diffs ** (1.0 / p)

if __name__ == "__main__":
    print("--- EXTRACTING  FEATURE VECTORS ---")

    # Select continuous numerical columns
    numeric_cols = [
        'Year_Birth', 'Income', 'Kidhome', 'Teenhome', 'Recency', 
        'MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 
        'MntSweetProducts', 'MntGoldProds', 'NumDealsPurchases', 
        'NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases', 
        'NumWebVisitsMonth'
    ]
    
    # Convert numerical columns to a matrix
    numeric_matrix = df_campaign[numeric_cols].values
    vector_a = numeric_matrix[0]
    vector_b = numeric_matrix[1]
    
    print(f"Vector A (Row 0): {len(vector_a)} features")
    print(f"Vector B (Row 1): {len(vector_b)} features")
    
    print("\n--- CALCULATING MINKOWSKI DISTANCE FOR p = 1 TO 10 ---")
    
    # Calculate distance for each order p from 1 to 10
    p_values = list(range(1, 11))
    distances = []
    
    print("Order (p) | Minkowski Distance")
    for p_val in p_values:
        dist = calculate_minkowski_distance(vector_a, vector_b, p=p_val)
        distances.append(dist)
        print(f"  p = {p_val:<3} | {dist:<15.4f}")
        
    # Plot the distance vs. order parameter graph
    print("\nGenerating and displaying graph...")
    plt.figure(figsize=(8, 5))
    plt.plot(p_values, distances, marker='o', color='blue', linewidth=2, label='Minkowski Distance')
    plt.title('Minkowski Distance vs. Order Parameter (p)', fontsize=12, fontweight='bold')
    plt.xlabel('Order Parameter (p)', fontsize=11)
    plt.ylabel('Calculated Distance', fontsize=11)
    plt.xticks(p_values)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    
    # Save the plot as an image and display it on screen
    plt.savefig("minkowski_distance_plot.png")
    plt.show()