import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from config import DATABASE_URL, RETRAIN_THRESHOLD_PSI, RETRAIN_THRESHOLD_AUC
import database
from models.ensemble import AdaptiveEnsemble

def calculate_psi(expected: np.ndarray, actual: np.ndarray, num_buckets: int = 10) -> float:
    """
    Computes the Population Stability Index (PSI) between training (expected) 
    and production (actual) feature distributions.
    """
    # Remove nulls
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    
    if len(expected) == 0 or len(actual) == 0:
        return 0.0
        
    # Set bin boundaries based on expected distribution
    percentiles = np.linspace(0, 100, num_buckets + 1)
    buckets = np.percentile(expected, percentiles)
    # Ensure unique boundaries to prevent binning errors
    buckets = np.unique(buckets)
    if len(buckets) < 2:
        return 0.0
        
    # Count frequency in bins
    expected_counts, _ = np.histogram(expected, bins=buckets)
    actual_counts, _ = np.histogram(actual, bins=buckets)
    
    # Convert to fractions
    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)
    
    # Handle zero division by adding small epsilon
    expected_pct = np.where(expected_pct == 0, 0.0001, expected_pct)
    actual_pct = np.where(actual_pct == 0, 0.0001, actual_pct)
    
    # Calculate PSI
    psi_value = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi_value)

def monitor_production_drift(window_size: int = 200) -> dict:
    """
    Computes drift metrics for key features by comparing training database values
    against rolling window of live predictions.
    """
    engine = create_engine(DATABASE_URL)
    
    # 1. Load baseline training features
    try:
        df_base = pd.read_sql("SELECT * FROM customer_features", con=engine)
    except Exception as e:
        print("Training baseline features table not found:", e)
        return {"error": "Baseline features not found"}
        
    # 2. Load recent production feature values from model_monitoring
    # We query the logged predictions. Wait! The model_monitoring table stores the prediction outcomes
    # but we also need to store features there or extract features to check drift!
    # Let's check: in database.py, we created ModelMonitoring table:
    # CustomerID, PredictionTime, PredictionXGB, PredictionLGBM, PredictionEnsemble, WeightXGB, WeightLGBM, ActualChurn.
    # To detect data drift of features, we can fetch features of these CustomerIDs from customer_features 
    # OR we can store features in ModelMonitoring. 
    # An elegant and highly efficient way is to join ModelMonitoring and customer_features by CustomerID
    # to see which customers are being queried in production, or check drift on predicted probabilities!
    # Let's check drift of the prediction probabilities themselves (concept drift proxy), 
    # and drift of the features by mapping CustomerID back.
    # Let's implement: join ModelMonitoring and customer_features to retrieve features for queried customers.
    query = f"""
        SELECT f.* 
        FROM model_monitoring m
        JOIN customer_features f ON m.CustomerID = f.CustomerID
        ORDER BY m.PredictionTime DESC
        LIMIT {window_size}
    """
    try:
        df_prod = pd.read_sql(query, con=engine)
    except Exception as e:
        print("Could not query production logs:", e)
        return {"status": "NO_DATA", "details": "No prediction records logged yet."}
        
    if len(df_prod) < 20:
        return {
            "status": "INSUFFICIENT_DATA",
            "message": f"Only {len(df_prod)} production logs found. Need at least 20.",
            "overall_psi": 0.0,
            "feature_psis": {}
        }
        
    features = ['Tenure', 'TotalCharges', 'MonthlyCharges', 'ComplaintFreq', 'Satisfaction', 'Engagement', 'Usage', 'Payments', 'CHI']
    feature_psis = {}
    
    for feat in features:
        psi = calculate_psi(df_base[feat].values, df_prod[feat].values)
        feature_psis[feat] = psi
        
    # Overall PSI is the average of features PSI
    overall_psi = float(np.mean(list(feature_psis.values())))
    
    # Define drift status
    if overall_psi < 0.1:
        drift_status = "SMALL"
    elif overall_psi < RETRAIN_THRESHOLD_PSI:
        drift_status = "MEDIUM"
    else:
        drift_status = "LARGE"
        
    return {
        "status": "SUCCESS",
        "overall_psi": overall_psi,
        "drift_status": drift_status,
        "feature_psis": feature_psis
    }

def handle_drift_response(drift_status: str, overall_psi: float):
    """
    Applies mitigation strategy based on drift severity:
    - SMALL: Log and keep models.
    - MEDIUM: Recalculate ensemble weights on recent data.
    - LARGE: Trigger model retraining.
    """
    print(f"Drift mitigation invoked. Severity: {drift_status} (PSI: {overall_psi:.4f})")
    
    if drift_status == "SMALL":
        print("Action: No action needed. Model distributions are stable.")
        return "No action taken (Stable)"
        
    elif drift_status == "MEDIUM":
        print("Action: Medium drift detected. Re-calibrating ensemble weights...")
        ensemble = AdaptiveEnsemble()
        # Recalculate weights based on recent performance
        w_xgb, w_lgbm = ensemble.update_weights(window_size=150, min_records=20)
        return f"Weights updated: XGB={w_xgb:.3f}, LGBM={w_lgbm:.3f}"
        
    elif drift_status == "LARGE":
        print("Action: Large drift detected (PSI >= 0.25). Triggering automatic retraining pipeline...")
        # Run model retraining
        from models.train import train_and_track
        try:
            train_and_track()
            print("Retraining completed successfully and new models loaded!")
            return "Retrained models and logged to MLflow"
        except Exception as e:
            print(f"Error during retraining: {e}")
            return f"Retraining failed: {e}"
            
    return "Unknown drift status"
