import sys
from pathlib import Path
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

# Add project root to python path
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

from config import DATABASE_URL
from api.main import app, startup_event
import database

def run_simulation():
    print("======================================================================")
    print("                 LIVE PRODUCTION SIMULATION PROTOCOL                  ")
    print("======================================================================")
    
    # Initialize app startup (loads models, db tables)
    startup_event()
    
    client = TestClient(app)
    
    # Connect to DB to load simulation candidates
    engine = create_engine(DATABASE_URL)
    try:
        df_feats = pd.read_sql("SELECT * FROM customer_features LIMIT 100", con=engine)
    except Exception as e:
        print(f"Error loading features from database: {e}")
        print("Please run the pipeline runner (run.py) first to ingest and train.")
        return
        
    if len(df_feats) == 0:
        print("Database features table is empty. Please run run.py first.")
        return
        
    print(f"Loaded {len(df_feats)} customers for live prediction simulation.")
    
    # ----------------------------------------------------
    # Phase 1: Simulate Normal Production Predictions
    # ----------------------------------------------------
    print("\n--- Phase 1: Simulating Normal Live API Requests ---")
    predictions = []
    customer_ids = df_feats['CustomerID'].values[:30] # Use first 30
    
    for cid in customer_ids:
        row = df_feats[df_feats['CustomerID'] == cid].iloc[0]
        # Build request schema
        payload = {
            "CustomerID": float(row['CustomerID']),
            "Tenure": float(row['Tenure']),
            "TotalCharges": float(row['TotalCharges']),
            "MonthlyCharges": float(row['MonthlyCharges']),
            "ComplaintFreq": float(row['ComplaintFreq']),
            "Satisfaction": float(row['Satisfaction']),
            "Engagement": float(row['Engagement']),
            "Usage": float(row['Usage']),
            "Payments": float(row['Payments']),
            "CHI": float(row['CHI'])
        }
        
        response = client.post("/predict", json=payload)
        assert response.status_code == 200, f"Predict failed: {response.text}"
        data = response.json()
        predictions.append(data)
        
    print(f"Successfully processed {len(predictions)} standard live prediction requests.")
    print(f"Sample Prediction Response (CustomerID {predictions[0]['CustomerID']}):")
    print(f"  Ensemble Prob: {predictions[0]['PredictionEnsemble']:.4f}")
    print(f"  XGB Weight: {predictions[0]['WeightXGB']:.2f}, LGBM Weight: {predictions[0]['WeightLGBM']:.2f}")
    print(f"  Risk Class: {predictions[0]['ChurnRisk']}")
    if predictions[0]['SHAP_Explanation']:
        print("  SHAP Churn Drivers (Local Explainability):")
        for driver in predictions[0]['SHAP_Explanation']['churn_drivers'][:2]:
            print(f"    - {driver['feature']}: val={driver['value']:.2f}, SHAP={driver['shap_value']:.4f}")
            
    # ----------------------------------------------------
    # Phase 2: Simulate Closed-Loop Feedback & Weight Update
    # ----------------------------------------------------
    print("\n--- Phase 2: Simulating Ground Truth Feedback (Closed-Loop) ---")
    # Feed back actual outcomes for 25 customers to trigger adaptive weights re-scale
    for i, cid in enumerate(customer_ids[:25]):
        # Mock actual churn (matching prediction mostly to simulate good learning, or random)
        pred_val = predictions[i]['PredictionEnsemble']
        actual_churn = 1 if pred_val >= 0.5 else 0
        
        # Call feedback endpoint
        fb_resp = client.post(f"/feedback?CustomerID={cid}&ActualChurn={actual_churn}")
        assert fb_resp.status_code == 200, f"Feedback failed: {fb_resp.text}"
        
    print("Feedback submitted. Current Model Weights retrieved from /model_metrics:")
    metrics_resp = client.get("/model_metrics")
    print(metrics_resp.json())
    
    # ----------------------------------------------------
    # Phase 3: Simulate Data Drift (Service Outage)
    # ----------------------------------------------------
    print("\n--- Phase 3: Simulating Severe Production Feature Drift ---")
    print("Outage Simulation: Live complaints spike and satisfaction drops to zero.")
    # Predict for 50 customers with severe drift perturbations
    drift_customers = df_feats['CustomerID'].values[30:80]
    for cid in drift_customers:
        row = df_feats[df_feats['CustomerID'] == cid].iloc[0]
        # Drift: increase ComplaintFreq and set satisfaction to 0
        payload = {
            "CustomerID": float(row['CustomerID']),
            "Tenure": float(row['Tenure']),
            "TotalCharges": float(row['TotalCharges']),
            "MonthlyCharges": float(row['MonthlyCharges']) * 1.5, # Spent increases (pricing change)
            "ComplaintFreq": float(row['ComplaintFreq']) + 5.0, # Complaints skyrocket
            "Satisfaction": 0.0, # Satisfaction plummets
            "Engagement": float(row['Engagement']),
            "Usage": float(row['Usage']),
            "Payments": float(row['Payments']),
            "CHI": float(row['CHI'])
        }
        client.post("/predict", json=payload)
        
    print("Data drift simulation loaded into prediction registry.")
    
    # ----------------------------------------------------
    # Phase 4: Run Drift Monitoring & Mitigation Trigger
    # ----------------------------------------------------
    print("\n--- Phase 4: Running Live Drift Detection & Adaptive Response ---")
    drift_resp = client.get("/drift_status")
    assert drift_resp.status_code == 200, f"Drift status failed: {drift_resp.text}"
    drift_data = drift_resp.json()
    
    print("Drift Diagnostic Summary:")
    print(f"  Overall PSI: {drift_data['overall_psi']:.4f}")
    print(f"  Drift Category: {drift_data['drift_status']}")
    print("  Feature PSI details:")
    for feat, psi in drift_data['feature_psis'].items():
        print(f"    - {feat}: {psi:.4f}")
    print(f"  Adaptive Response Action: {drift_data['action_taken']}")
    
    print("\n======================================================================")
    print("                  SIMULATION COMPLETED SUCCESSFULLY!                  ")
    print("======================================================================")

if __name__ == "__main__":
    run_simulation()
