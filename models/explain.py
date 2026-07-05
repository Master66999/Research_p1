import shap
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend to avoid GUI errors
import matplotlib.pyplot as plt
from pathlib import Path
from config import MODEL_DIR
import joblib

class ChurnExplainer:
    def __init__(self, model=None, training_data=None):
        self.model = model
        self.training_data = training_data
        self.explainer = None
        
        if model is not None and training_data is not None:
            self.init_explainer()
            
    def init_explainer(self):
        # We can use TreeExplainer for tree-based models like XGB/LGBM
        # Handle cases where model is wrapped or needs exact signature
        try:
            self.explainer = shap.TreeExplainer(self.model)
            print("Successfully initialized SHAP TreeExplainer.")
        except Exception as e:
            # Fallback to general Explainer
            self.explainer = shap.Explainer(self.model, self.training_data)
            print(f"Initialized general SHAP Explainer: {e}")
            
    def save_global_explanations(self, output_dir: Path, feature_names):
        """Generates and saves global SHAP summary bar and density plots."""
        if self.explainer is None or self.training_data is None:
            print("SHAP Explainer or training data not initialized. Skipping global plots.")
            return
            
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Calculate SHAP values for training data
        shap_values = self.explainer(self.training_data)
        
        # 1. Summary Plot (Density/Beeswarm)
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, self.training_data, show=False)
        plt.title("SHAP Feature Importance (Beeswarm)", fontsize=14, pad=15)
        plt.tight_layout()
        plt.savefig(output_dir / "shap_summary_beeswarm.png", dpi=150)
        plt.close()
        
        # 2. Bar Plot
        plt.figure(figsize=(10, 6))
        shap.plots.bar(shap_values, show=False)
        plt.title("SHAP Feature Importance (Bar)", fontsize=14, pad=15)
        plt.tight_layout()
        plt.savefig(output_dir / "shap_summary_bar.png", dpi=150)
        plt.close()
        
        print(f"Saved global SHAP plots to {output_dir}")
        
    def explain_local_prediction(self, customer_features_df: pd.DataFrame) -> dict:
        """
        Calculates feature contributions for a single customer.
        Returns a dictionary with top positive (churn drivers) and negative (retention drivers) features.
        """
        if self.explainer is None:
            # Load default XGBoost explainer if not loaded
            xgb_path = MODEL_DIR / "xgb_model.joblib"
            if xgb_path.exists():
                self.model = joblib.load(xgb_path)
                # We need some training data reference, or we can use tree_explainer which does not strictly require data
                self.explainer = shap.TreeExplainer(self.model)
            else:
                return {"error": "SHAP Explainer not initialized, and no saved model found."}
                
        # Calculate SHAP values
        shap_vals = self.explainer(customer_features_df)
        
        # Extract features and their contributions
        contribs = []
        for i, col in enumerate(customer_features_df.columns):
            val = float(customer_features_df.iloc[0][col])
            contrib = float(shap_vals.values[0][i])
            contribs.append({
                "feature": col,
                "value": val,
                "shap_value": contrib
            })
            
        # Sort by SHAP value magnitude
        contribs = sorted(contribs, key=lambda x: x["shap_value"], reverse=True)
        
        # Churn drivers: Positive SHAP values (increase probability of churn)
        churn_drivers = [c for c in contribs if c["shap_value"] > 0]
        # Retention drivers: Negative SHAP values (decrease probability of churn)
        retention_drivers = [c for c in contribs if c["shap_value"] < 0]
        
        # Re-sort retention drivers so the most negative (strongest retention factor) is first
        retention_drivers = sorted(retention_drivers, key=lambda x: x["shap_value"])
        
        return {
            "prediction_contribution": float(np.sum(shap_vals.values[0])),
            "base_value": float(shap_vals.base_values[0]) if hasattr(shap_vals.base_values, '__len__') else float(shap_vals.base_values),
            "churn_drivers": churn_drivers[:3],     # Top 3
            "retention_drivers": retention_drivers[:3] # Top 3
        }
