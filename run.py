import sys
import os
from pathlib import Path

# Add project root to python path
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

from database import init_db
from ingestion.load import load_data
from features.pipeline import run_feature_pipeline
from eda import run_eda
from models.train import train_and_track

def main():
    print("======================================================================")
    print("   ADAPTIVE DRIFT-AWARE EXPLAINABLE ENSEMBLE CHURN PIPELINE RUNNER    ")
    print("======================================================================")
    
    # Ensure database is initialized
    print("\n[Phase 1] Initializing Database Schema...")
    init_db()
    
    # 1. Ingestion Layer
    print("\n[Phase 2] Executing Data Ingestion Layer...")
    load_data()
    
    # 2. EDA Layer
    print("\n[Phase 3] Executing Exploratory Data Analysis...")
    try:
        run_eda()
    except Exception as e:
        print(f"Warning: EDA generation failed: {e}")
        
    # 3. Feature Engineering
    print("\n[Phase 4] Executing Feature Engineering Pipeline...")
    run_feature_pipeline()
    
    # 4. Model Training & MLflow Tracking
    print("\n[Phase 5] Executing Model Training, SHAP Explanation, and MLflow Tracking...")
    train_and_track()
    
    print("\n======================================================================")
    print("                      ALL PIPELINE PHASES COMPLETE!                    ")
    print("======================================================================")
    print("You can now start the FastAPI backend server using:")
    print("    uvicorn api.main:app --reload --port 8000")
    print("======================================================================")

if __name__ == "__main__":
    main()
