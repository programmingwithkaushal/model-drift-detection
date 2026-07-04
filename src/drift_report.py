import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
import pickle
import os

def main():
    print("Generating Evidently AI Drift Report...")
    
    # Load datasets
    reference_data = pd.read_csv('data/reference.csv')
    current_data = pd.read_csv('data/current.csv')

    # Load model to generate predictions
    with open('models/model.pkl', 'rb') as f:
        model = pickle.load(f)
        
    # Generate predictions
    X_ref = reference_data.drop('target', axis=1)
    X_curr = current_data.drop('target', axis=1)
    
    reference_data['prediction'] = model.predict(X_ref)
    current_data['prediction'] = model.predict(X_curr)

    # Initialize Evidently Report
    report = Report(metrics=[
        DataDriftPreset(),
    ])
    
    # Run report computation
    print("Calculating metrics and building the report...")
    result = report.run(reference_data=reference_data, current_data=current_data)
    
    # Save report
    os.makedirs('reports', exist_ok=True)
    report_path = 'reports/model_drift_report.html'
    if hasattr(result, 'save_html'):
        result.save_html(report_path)
    elif hasattr(report, 'save_html'): # fallback for older versions
        report.save_html(report_path)
    elif hasattr(report, 'save'):
        report.save(report_path)
    else:
        # evidently 0.7 fallback if save_html is not on result
        result.save(report_path)
    
    print(f"\n[SUCCESS] Drift report generated successfully!")
    print(f"Open '{report_path}' in your browser to view the interactive dashboard.")

if __name__ == "__main__":
    main()
