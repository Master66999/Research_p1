import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sqlalchemy import create_engine
from config import DATABASE_URL, MODEL_DIR
import joblib

class AdaptiveEnsemble:
    def __init__(self, xgb_model_path=None, lgbm_model_path=None):
        self.engine = create_engine(DATABASE_URL)
        
        # Load models
        xgb_path = xgb_model_path or (MODEL_DIR / "xgb_model.joblib")
        lgbm_path = lgbm_model_path or (MODEL_DIR / "lgbm_model.joblib")
        
        try:
            self.xgb_model = joblib.load(xgb_path)
            print("Loaded XGBoost model from", xgb_path)
        except Exception as e:
            self.xgb_model = None
            print("XGBoost model file not found or couldn't be loaded:", e)
            
        try:
            self.lgbm_model = joblib.load(lgbm_path)
            print("Loaded LightGBM model from", lgbm_path)
        except Exception as e:
            self.lgbm_model = None
            print("LightGBM model file not found or couldn't be loaded:", e)
            
        # Defaults
        self.w_xgb = 0.5
        self.w_lgbm = 0.5
        
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Calculates ensemble probabilities: 
        P(Ensemble) = w_xgb * P(XGB) + w_lgbm * P(LGBM)
        """
        if self.xgb_model is None or self.lgbm_model is None:
            raise ValueError("Base models are not fully trained or loaded.")
            
        # Predict probabilities of class 1 (churn)
        p_xgb = self.xgb_model.predict_proba(X)[:, 1]
        p_lgbm = self.lgbm_model.predict_proba(X)[:, 1]
        
        p_ensemble = (self.w_xgb * p_xgb) + (self.w_lgbm * p_lgbm)
        return p_ensemble
        
    def update_weights(self, window_size: int = 100, min_records: int = 20):
        """
        Queries recent labeled predictions in model_monitoring table and 
        re-calculates ensemble weights based on relative ROC-AUC.
        """
        query = f"""
            SELECT PredictionXGB, PredictionLGBM, ActualChurn 
            FROM model_monitoring 
            WHERE ActualChurn IS NOT NULL 
            ORDER BY PredictionTime DESC 
            LIMIT {window_size}
        """
        try:
            df_recent = pd.read_sql(query, con=self.engine)
        except Exception as e:
            print("Could not query model_monitoring table:", e)
            return self.w_xgb, self.w_lgbm
            
        if len(df_recent) < min_records:
            print(f"Insufficient labeled data for weight update (Found {len(df_recent)}, required {min_records}). Keeping weights static at: XGB: {self.w_xgb:.3f}, LGBM: {self.w_lgbm:.3f}")
            return self.w_xgb, self.w_lgbm
            
        # Check if actuals have both classes (required for ROC-AUC)
        unique_classes = df_recent['ActualChurn'].nunique()
        if unique_classes < 2:
            print("Only one class present in recent labels. Skipping ensemble weight update.")
            return self.w_xgb, self.w_lgbm
            
        # Calculate AUC for each model
        auc_xgb = roc_auc_score(df_recent['ActualChurn'], df_recent['PredictionXGB'])
        auc_lgbm = roc_auc_score(df_recent['ActualChurn'], df_recent['PredictionLGBM'])
        
        # Avoid dividing by zero and clamp minimum AUC to 0.5 (random guess) for scaling stability
        auc_xgb_clamped = max(auc_xgb, 0.5)
        auc_lgbm_clamped = max(auc_lgbm, 0.5)
        
        total_auc = auc_xgb_clamped + auc_lgbm_clamped
        self.w_xgb = auc_xgb_clamped / total_auc
        self.w_lgbm = auc_lgbm_clamped / total_auc
        
        print(f"Dynamic weights updated: XGB Weight = {self.w_xgb:.4f} (AUC: {auc_xgb:.4f}), LGBM Weight = {self.w_lgbm:.4f} (AUC: {auc_lgbm:.4f})")
        return self.w_xgb, self.w_lgbm
