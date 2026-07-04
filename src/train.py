import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pickle
import os

def load_data():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    return df

def main():
    # Ensure directories exist
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    # Load dataset
    df = load_data()
    
    # Split into train/reference and test/current_base
    X = df.drop('target', axis=1)
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)
    
    # Save reference dataset (Task 2)
    reference_df = X_train.copy()
    reference_df['target'] = y_train
    reference_df.to_csv('data/reference.csv', index=False)
    
    # Save a clean base for current dataset
    current_base_df = X_test.copy()
    current_base_df['target'] = y_test
    current_base_df.to_csv('data/current_base.csv', index=False)
    
    # Task 1: Train Logistic Regression
    lr_model = LogisticRegression(max_iter=10000)
    lr_model.fit(X_train, y_train)
    
    # Bonus: Train Random Forest for comparison
    rf_model = RandomForestClassifier(random_state=42)
    rf_model.fit(X_train, y_train)
    
    # Evaluate
    y_pred_lr = lr_model.predict(X_test)
    y_pred_rf = rf_model.predict(X_test)
    
    print("Logistic Regression Performance (Baseline):")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred_lr):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred_lr):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred_lr):.4f}")
    print(f"F1-score:  {f1_score(y_test, y_pred_lr):.4f}")
    
    print("\nRandom Forest Performance (Bonus):")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred_rf):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred_rf):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred_rf):.4f}")
    print(f"F1-score:  {f1_score(y_test, y_pred_rf):.4f}")
    
    # Save models
    with open('models/model.pkl', 'wb') as f:
        pickle.dump(lr_model, f)
        
    with open('models/rf_model.pkl', 'wb') as f:
        pickle.dump(rf_model, f)
        
    print("\n[SUCCESS] Models saved to 'models/' directory.")
    print("[SUCCESS] Reference dataset saved to 'data/reference.csv'.")

if __name__ == "__main__":
    main()
