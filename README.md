# Model Drift with Evidently AI

This project demonstrates how to build a simple machine learning model, simulate model drift, and generate an Evidently AI report to detect changes in data distributions and model performance.

## Objective
Build a simple machine learning model, simulate model drift, and generate an Evidently AI report. Learn model training, saving, production data simulation, drift detection, and GitHub project organization.

## Dataset
Uses the **Breast Cancer Wisconsin Dataset** from scikit-learn.

## Project Structure
```text
model-drift-evidently/
├── data/
│   ├── reference.csv
│   └── current.csv
├── models/
│   ├── model.pkl
│   └── rf_model.pkl
├── reports/
│   └── model_drift_report.html
├── src/
│   ├── train.py
│   ├── simulate_drift.py
│   └── drift_report.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup and Installation

1. Clone this repository (if hosted on GitHub).
2. Create a virtual environment and activate it (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Execution Steps

1. **Train the Model & Create Reference Data:**
   Run the training script to train a Logistic Regression model (and a Random Forest for comparison) on the dataset. This will also create the `reference.csv` dataset in the `data/` folder and save the trained model to `models/model.pkl`.
   ```bash
   python src/train.py
   ```

2. **Simulate Model Drift:**
   Run the drift simulation script to add Gaussian noise to a continuous feature (`mean radius`), shift `mean texture`, and flip 10% of the target labels to simulate data and target drift. This creates the `current.csv` dataset.
   ```bash
   python src/simulate_drift.py
   ```

3. **Generate Evidently AI Report:**
   Run the report generation script to compare the `reference.csv` and `current.csv` datasets using Evidently AI.
   ```bash
   python src/drift_report.py
   ```

## Expected Outputs
- `models/model.pkl` & `models/rf_model.pkl`: Serialized machine learning models.
- `data/reference.csv`: Baseline data used for model training.
- `data/current.csv`: Drifted production-like data.
- `reports/model_drift_report.html`: An interactive HTML dashboard showing Data Drift, Target Drift, and Classification Performance.

## Learnings & Observations
- **Data Drift:** By adding Gaussian noise and shifting features, the Evidently report visually highlighted the statistical changes (e.g., changes in distribution for 'mean radius' and 'mean texture').
- **Target Drift:** Flipping 10% of labels successfully triggered target drift detection, demonstrating how real-world data labels can degrade over time.
- **Model Performance:** The classification report clearly showed how the simulated drift degraded model accuracy, precision, and recall on the `current.csv` dataset compared to the baseline `reference.csv`. Evidently provides an excellent visual representation of this drop in quality.

## Conclusion
This project successfully simulates and detects model drift using Evidently AI, providing an essential foundation for production machine learning monitoring.
