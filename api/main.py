from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session
from datetime import datetime
import pandas as pd
import numpy as np

from config import MODEL_DIR, CUTOFF_DATE, RETRAIN_THRESHOLD_AUC, RETRAIN_THRESHOLD_PSI
from database import get_db, init_db, ModelMonitoring, CustomerFeature
from api.schemas import PredictRequest, PredictResponse, BatchPredictRequest, BatchPredictResponse, ModelMetricsResponse, DriftStatusResponse
from models.ensemble import AdaptiveEnsemble
from models.explain import ChurnExplainer
from monitoring.drift import monitor_production_drift, handle_drift_response

app = FastAPI(
    title="Adaptive Drift-Aware Explainable Churn Prediction API",
    description="Production MLOps customer analytics API with dynamic ensemble weights, SHAP explanations, and drift monitoring",
    version="1.0.0"
)

# Global instances loaded on startup
ensemble = None
explainer = None

@app.on_event("startup")
def startup_event():
    global ensemble, explainer
    init_db()
    # Load adaptive ensemble layer
    ensemble = AdaptiveEnsemble()
    
    # Initialize explainer using XGBoost production model
    xgb_path = MODEL_DIR / "xgb_model.joblib"
    if xgb_path.exists():
        import joblib
        xgb_model = joblib.load(xgb_path)
        explainer = ChurnExplainer(xgb_model)
    else:
        explainer = ChurnExplainer()
        print("Warning: Production models not found. Please run training first.")

def compute_chi_if_missing(req: PredictRequest) -> float:
    """Computes Customer Health Index (CHI) using the research formula if not provided."""
    if req.CHI is not None:
        return req.CHI
    # CHI = 0.30*Engagement + 0.30*Usage + 0.20*Payments + 0.20*Satisfaction
    # We assume satisfaction, engagement, usage, payments are already scaled [0, 1] in request
    return float(0.30 * req.Engagement + 0.30 * req.Usage + 0.20 * req.Payments + 0.20 * req.Satisfaction)

def format_features_df(req: PredictRequest, chi_val: float) -> pd.DataFrame:
    """Formats request into a 1-row DataFrame aligned with training features schema."""
    feature_dict = {
        "Tenure": [float(req.Tenure)],
        "TotalCharges": [float(req.TotalCharges)],
        "MonthlyCharges": [float(req.MonthlyCharges)],
        "ComplaintFreq": [float(req.ComplaintFreq)],
        "Satisfaction": [float(req.Satisfaction)],
        "Engagement": [float(req.Engagement)],
        "Usage": [float(req.Usage)],
        "Payments": [float(req.Payments)],
        "CHI": [chi_val]
    }
    return pd.DataFrame(feature_dict)

@app.get("/health")
def health():
    return {"status": "OK", "timestamp": datetime.now().isoformat()}

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest, db: Session = Depends(get_db)):
    global ensemble, explainer
    if ensemble is None or ensemble.xgb_model is None:
        raise HTTPException(status_code=503, detail="Models not loaded. Call training pipeline first.")
        
    chi_val = compute_chi_if_missing(request)
    df_features = format_features_df(request, chi_val)
    
    # 1. Run predictions
    p_xgb = float(ensemble.xgb_model.predict_proba(df_features)[:, 1][0])
    p_lgbm = float(ensemble.lgbm_model.predict_proba(df_features)[:, 1][0])
    
    # Recalculate weights if monitor logs exist (done dynamically)
    p_ensemble = float((ensemble.w_xgb * p_xgb) + (ensemble.w_lgbm * p_lgbm))
    
    # Churn threshold classification (0.5)
    risk = 1 if p_ensemble >= 0.5 else 0
    
    # 2. Local explanation
    explanation = None
    if explainer is not None and explainer.explainer is not None:
        try:
            explanation = explainer.explain_local_prediction(df_features)
        except Exception as e:
            print("SHAP local prediction failed:", e)
            
    # 3. Log to DB for drift and weight monitoring
    log_entry = ModelMonitoring(
        CustomerID=request.CustomerID,
        PredictionTime=datetime.utcnow(),
        PredictionXGB=p_xgb,
        PredictionLGBM=p_lgbm,
        PredictionEnsemble=p_ensemble,
        WeightXGB=ensemble.w_xgb,
        WeightLGBM=ensemble.w_lgbm
    )
    db.add(log_entry)
    db.commit()
    
    return PredictResponse(
        CustomerID=request.CustomerID,
        PredictionXGB=p_xgb,
        PredictionLGBM=p_lgbm,
        PredictionEnsemble=p_ensemble,
        WeightXGB=ensemble.w_xgb,
        WeightLGBM=ensemble.w_lgbm,
        ChurnRisk=risk,
        SHAP_Explanation=explanation
    )

@app.post("/batch_predict", response_model=BatchPredictResponse)
def batch_predict(request: BatchPredictRequest, db: Session = Depends(get_db)):
    global ensemble
    if ensemble is None or ensemble.xgb_model is None:
        raise HTTPException(status_code=503, detail="Models not loaded.")
        
    results = []
    for customer in request.customers:
        res = predict(customer, db)
        results.append(res)
        
    return BatchPredictResponse(predictions=results)

@app.get("/model_metrics", response_model=ModelMetricsResponse)
def model_metrics():
    global ensemble
    if ensemble is None:
        raise HTTPException(status_code=503, detail="Model ensemble layer not initialized.")
    return ModelMetricsResponse(
        XGB_Weight=ensemble.w_xgb,
        LGBM_Weight=ensemble.w_lgbm,
        CutoffDate=CUTOFF_DATE,
        RetrainThresholdAUC=RETRAIN_THRESHOLD_AUC,
        RetrainThresholdPSI=RETRAIN_THRESHOLD_PSI
    )

@app.get("/drift_status", response_model=DriftStatusResponse)
def drift_status(background_tasks: BackgroundTasks):
    """
    Computes Population Stability Index (PSI) to check feature drift.
    Triggers adaptive mitigation (weight adjustments or full retraining) in background.
    """
    drift_res = monitor_production_drift(window_size=150)
    
    if drift_res.get("status") != "SUCCESS":
        return DriftStatusResponse(
            status="INSUFFICIENT_LOGS",
            overall_psi=0.0,
            drift_status="NONE",
            feature_psis={},
            action_taken="Need more production data logs to perform drift checks."
        )
        
    overall_psi = drift_res["overall_psi"]
    d_status = drift_res["drift_status"]
    feature_psis = drift_res["feature_psis"]
    
    # Run adaptive response (dynamic weights/retraining)
    action = handle_drift_response(d_status, overall_psi)
    
    # If model is retrained, we should hot-reload models inside the current process
    if d_status == "LARGE":
        background_tasks.add_task(startup_event)
        
    return DriftStatusResponse(
        status="SUCCESS",
        overall_psi=overall_psi,
        drift_status=d_status,
        feature_psis=feature_psis,
        action_taken=action
    )

@app.post("/feedback")
def submit_feedback(CustomerID: float, ActualChurn: int, db: Session = Depends(get_db)):
    """
    Submits ground truth (feedback) for a customer's churn prediction,
    enabling closed-loop accuracy monitoring and adaptive weight re-scaling.
    """
    # Find latest prediction log for this customer
    log = db.query(ModelMonitoring).filter(ModelMonitoring.CustomerID == CustomerID).order_by(ModelMonitoring.PredictionTime.desc()).first()
    
    if not log:
        raise HTTPException(status_code=404, detail=f"No prediction logs found for CustomerID: {CustomerID}")
        
    log.ActualChurn = ActualChurn
    db.commit()
    
    # Trigger ensemble weight updates in background based on the new labeled data
    global ensemble
    if ensemble is not None:
        # Trigger weight update on active ensemble instance
        ensemble.update_weights(window_size=100, min_records=20)
        
    return {"status": "SUCCESS", "message": f"Recorded churn feedback for customer {CustomerID} and recalculated ensemble weights."}
