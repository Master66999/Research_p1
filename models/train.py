import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb
import lightgbm as lgb
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm
import joblib
from pathlib import Path

from config import DATABASE_URL, MODEL_DIR, MLFLOW_TRACKING_URI
from models.explain import ChurnExplainer

def evaluate_model(model, X_test, y_test, model_name):
    """Computes standard classification evaluation metrics."""
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
        "auc": float(roc_auc_score(y_test, probs))
    }
    print(f"Metrics for {model_name}:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    return metrics

def train_and_track():
    print("Initializing Model Training and Experiment Tracking Layer...")
    
    # Set MLflow tracking URI
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("Adaptive_Ensemble_Churn_Analytics")
    
    # 1. Load data
    engine = create_engine(DATABASE_URL)
    df = pd.read_sql("SELECT * FROM customer_features", con=engine)
    if len(df) == 0:
        raise ValueError("No customer features found in DB. Run feature engineering first.")
        
    X_full = df.drop(columns=['CustomerID', 'Churn'])
    y = df['Churn']
    
    # Feature configurations
    features_no_chi = ['Tenure', 'TotalCharges', 'MonthlyCharges', 'ComplaintFreq', 'Satisfaction', 'Engagement', 'Usage', 'Payments']
    features_with_chi = ['Tenure', 'TotalCharges', 'MonthlyCharges', 'ComplaintFreq', 'Satisfaction', 'Engagement', 'Usage', 'Payments', 'CHI']
    
    # Train-test split
    X_train_full, X_test_full, y_train, y_test = train_test_split(X_full, y, test_size=0.2, random_state=42, stratify=y)
    
    # Store test indices or data if needed for calibration/drift
    
    configs = [
        {"name": "LogisticRegression", "features": features_no_chi, "use_chi": False, "model": LogisticRegression(max_iter=1000, random_state=42)},
        {"name": "LogisticRegression", "features": features_with_chi, "use_chi": True, "model": LogisticRegression(max_iter=1000, random_state=42)},
        {"name": "RandomForest", "features": features_no_chi, "use_chi": False, "model": RandomForestClassifier(n_estimators=100, random_state=42)},
        {"name": "RandomForest", "features": features_with_chi, "use_chi": True, "model": RandomForestClassifier(n_estimators=100, random_state=42)},
        {"name": "XGBoost", "features": features_no_chi, "use_chi": False, "model": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)},
        {"name": "XGBoost", "features": features_with_chi, "use_chi": True, "model": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)},
        {"name": "LightGBM", "features": features_no_chi, "use_chi": False, "model": lgb.LGBMClassifier(random_state=42)},
        {"name": "LightGBM", "features": features_with_chi, "use_chi": True, "model": lgb.LGBMClassifier(random_state=42)}
    ]
    
    results = []
    
    for cfg in configs:
        model_name = cfg["name"]
        use_chi = cfg["use_chi"]
        features_list = cfg["features"]
        model = cfg["model"]
        
        run_name = f"{model_name}_{'with' if use_chi else 'no'}_CHI"
        print(f"\n--- Running experiment: {run_name} ---")
        
        X_tr = X_train_full[features_list]
        X_te = X_test_full[features_list]
        
        with mlflow.start_run(run_name=run_name) as run:
            # Log params
            mlflow.log_param("model_type", model_name)
            mlflow.log_param("use_chi", use_chi)
            mlflow.log_param("num_features", len(features_list))
            
            # Train
            model.fit(X_tr, y_train)
            
            # Evaluate
            metrics = evaluate_model(model, X_te, y_test, run_name)
            
            # Log metrics
            for k, v in metrics.items():
                mlflow.log_metric(k, v)
                
            # Log model
            if model_name == "XGBoost":
                mlflow.xgboost.log_model(model, "model")
            elif model_name == "LightGBM":
                mlflow.lightgbm.log_model(model, "model")
            else:
                mlflow.sklearn.log_model(model, "model")
                
            # Record result
            cfg_res = cfg.copy()
            cfg_res.update(metrics)
            results.append(cfg_res)
            
            # Save production versions of models (trained with CHI)
            if use_chi:
                if model_name == "XGBoost":
                    joblib.dump(model, MODEL_DIR / "xgb_model.joblib")
                    print(f"Saved production XGBoost model to {MODEL_DIR / 'xgb_model.joblib'}")
                elif model_name == "LightGBM":
                    joblib.dump(model, MODEL_DIR / "lgbm_model.joblib")
                    print(f"Saved production LightGBM model to {MODEL_DIR / 'lgbm_model.joblib'}")
                    
    # Generate SHAP explanations for the final production models
    print("\nGenerating SHAP explanations for production XGBoost model...")
    # Train set with CHI for reference
    X_train_chi = X_train_full[features_with_chi]
    xgb_prod = joblib.load(MODEL_DIR / "xgb_model.joblib")
    
    explainer = ChurnExplainer(xgb_prod, X_train_chi)
    
    # Save SHAP plots
    plot_dir = MODEL_DIR / "plots"
    explainer.save_global_explanations(plot_dir, features_with_chi)
    
    # Log plots in mlflow for XGBoost run
    # Let's find the active/last run and log artifact
    # Note: MLflow artifacts can be logged using mlflow.log_artifacts
    with mlflow.start_run(run_name="SHAP_Global_Explanations") as shap_run:
        mlflow.log_artifacts(str(plot_dir), artifact_path="shap_plots")
        
    print("Baseline model training, SHAP explanations, and MLflow tracking complete!")
    
    # Create comparison table
    df_res = pd.DataFrame(results)
    print("\n--- Summary of Model Results ---")
    print(df_res[['name', 'use_chi', 'auc', 'f1', 'accuracy']])

if __name__ == "__main__":
    train_and_track()
