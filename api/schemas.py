from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class PredictRequest(BaseModel):
    CustomerID: float
    Tenure: float
    TotalCharges: float
    MonthlyCharges: float
    ComplaintFreq: float
    Satisfaction: float
    Engagement: float
    Usage: float
    Payments: float
    CHI: Optional[float] = None

class ChurnDriver(BaseModel):
    feature: str
    value: float
    shap_value: float

class SHAPExplanation(BaseModel):
    prediction_contribution: float
    base_value: float
    churn_drivers: List[ChurnDriver]
    retention_drivers: List[ChurnDriver]

class PredictResponse(BaseModel):
    CustomerID: float
    PredictionXGB: float
    PredictionLGBM: float
    PredictionEnsemble: float
    WeightXGB: float
    WeightLGBM: float
    ChurnRisk: int
    SHAP_Explanation: Optional[Dict[str, Any]] = None

class BatchPredictRequest(BaseModel):
    customers: List[PredictRequest]

class BatchPredictResponse(BaseModel):
    predictions: List[PredictResponse]

class ModelMetricsResponse(BaseModel):
    XGB_Weight: float
    LGBM_Weight: float
    CutoffDate: str
    RetrainThresholdAUC: float
    RetrainThresholdPSI: float

class DriftStatusResponse(BaseModel):
    status: str
    overall_psi: float
    drift_status: str
    feature_psis: Dict[str, float]
    action_taken: str
