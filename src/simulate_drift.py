import pandas as pd
import numpy as np
import os

def main():
    print("Simulating model drift...")
    
    # Load the base current data to apply drift
    if os.path.exists('data/current_base.csv'):
        df = pd.read_csv('data/current_base.csv')
    else:
        # Fallback to reference if current_base doesn't exist
        print("Warning: data/current_base.csv not found. Using data/reference.csv")
        df = pd.read_csv('data/reference.csv')

    # Task 3: Simulate drift
    np.random.seed(42)
    
    # 1. Add Gaussian noise to a continuous feature
    if 'mean radius' in df.columns:
        noise = np.random.normal(0, 5.0, df.shape[0])
        df['mean radius'] = df['mean radius'] + noise
        print("- Added Gaussian noise to 'mean radius'")

    # 2. Shift features
    if 'mean texture' in df.columns:
        df['mean texture'] = df['mean texture'] * 1.5
        print("- Shifted 'mean texture' by multiplying by 1.5")

    # 3. Flip 10% of labels (Target drift)
    n_flip = int(0.1 * df.shape[0])
    flip_indices = np.random.choice(df.index, n_flip, replace=False)
    df.loc[flip_indices, 'target'] = 1 - df.loc[flip_indices, 'target']
    print(f"- Flipped labels for {n_flip} samples (10% target drift)")
    
    # Save the drifted data as current.csv
    df.to_csv('data/current.csv', index=False)
    print("\n[SUCCESS] Drift simulated and saved to 'data/current.csv'")

if __name__ == "__main__":
    main()
