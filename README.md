# Adaptive Drift-Aware Explainable Ensemble Framework using XGBoost and LightGBM for Customer Analytics in Production MLOps Environments

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.80%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![MLflow](https://img.shields.io/badge/MLflow-2.0%2B-0194E2.svg)](https://mlflow.org/)
[![Docker Compose](https://img.shields.io/badge/Docker%20Compose-v3.8-2496ED.svg)](https://www.docker.com/)

An end-to-end, production-grade MLOps system that addresses data and concept drift in transactional customer churn prediction. This project implements a novel **performance-based dynamic ensemble weighting layer** combined with **live Population Stability Index (PSI) drift monitoring** and **SHAP explainability**.

---

## 1. Core Research Contributions

In production machine learning environments, customer behaviors shift over time, leading to performance degradation (concept and data drift). This framework introduces two main solutions:

1. **Adaptive Ensemble Layer**: Rather than using a static $0.5 \times \text{XGBoost} + 0.5 \times \text{LightGBM}$ weighting, the ensemble dynamically recalculates base estimator weights based on their relative rolling ROC-AUC on live production labels (submitted via a closed-loop feedback endpoint):
   $$w_{XGB} = \frac{AUC_{XGB}}{AUC_{XGB} + AUC_{LGBM}}$$
2. **Drift-Aware Response Loop**: Livestreamed features are monitored against training baselines using feature-by-feature PSI. The system automatically responds based on drift severity:
   - **Small Drift ($PSI < 0.1$)**: Normal operations.
   - **Medium Drift ($0.1 \le PSI < 0.25$)**: Recalibrate ensemble weights on recent performance.
   - **Large Drift ($PSI \ge 0.25$)**: Automatically trigger model retraining and log updated weights and plots to MLflow.
3. **Customer Health Index (CHI)**: Integrates and validates a custom research feature derived from transactional behavior:
   $$\text{CHI} = 0.30 \times \text{Engagement} + 0.30 \times \text{Usage} + 0.20 \times \text{Payments} + 0.20 \times \text{Satisfaction}$$

---

## 2. System Architecture

```mermaid
flowchart TD
    Raw[Online Retail Excel Dataset] -->|Extract & Validate| Ingest[PostgreSQL / SQLite raw_transactions]
    Ingest -->|Temporal Segmentation| Features[Feature Engineering Pipeline]
    Features -->|Compute RFM & CHI| DBFeats[customer_features Table]
    
    DBFeats -->|Train-Test Split| Train[Model Training Layer]
    Train -->|Log params, metrics & models| MLflow[MLflow Tracking Server]
    Train -->|Generate bar & beeswarm| SHAP[SHAP Explainer]
    Train -->|Save estimators| Storage[(Joblib Storage)]
    
    Storage -->|Load Base Models| API[FastAPI Predict Service]
    API -->|Log requests| DBLogs[model_monitoring Table]
    API -->|Return Prediction & SHAP drivers| Client[API Client]
    
    DBLogs -->|Join with features| Drift[PSI Data Drift Monitor]
    Client -->|Submit Ground Truth| Feedback[Feedback API Endpoint]
    
    Feedback -->|Recalculate Accuracy| EnsembleWeights[Dynamic Weights Update]
    Drift -->|PSI >= 0.25 Alert| AutoRetrain[Orchestrator Retraining Trigger]
    AutoRetrain -->|Refit base models| Train
```

---

## 3. Directory Layout

```
reacher/
├── config.py                 # Configuration settings (database, MLflow, thresholds)
├── database.py               # SQLAlchemy database schemas & connections
├── eda.py                    # Script to analyze missingness & outliers and generate report
├── run.py                    # Orchestrator script to run ingestion, feature engineering, and training
├── simulate_production.py    # Closed-loop integration test simulating production traffic and drift
├── requirements.txt          # Project python package requirements
├── Dockerfile                # API Docker container setup
├── docker-compose.yml        # Multi-container orchestrator setup
│
├── ingestion/
│   ├── extract.py            # Extracts transaction rows from Excel
│   ├── validate.py           # Sanitizes data, drops missing IDs, and cleans returns
│   └── load.py               # Loads cleaned rows into database table
│
├── features/
│   └── pipeline.py           # Window splitting, RFM computation, and CHI scaling
│
├── models/
│   ├── train.py              # Models baseline training, testing, and MLflow logging
│   ├── explain.py            # Global and local SHAP explanation calculators
│   └── ensemble.py           # Performance-based dynamic weighting logic
│
└── api/
    ├── main.py               # FastAPI router and core endpoint business logic
    └── schemas.py            # Pydantic validation schemas
```

---

## 4. Setup & Installation

### Option A: Local Execution (SQLite-backed)

1. **Install Python Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Execute Ingestion & Training Pipeline**:
   ```bash
   python run.py
   ```
   This will:
   - Extract raw transactions from `dataset/Online Retail.xlsx`.
   - Initialize schema inside SQLite `reacher.db` and insert raw rows.
   - Run exploratory statistics and generate `eda_report.md`.
   - Calculate customer features (with/without CHI) and save to `customer_features` table.
   - Train Logistic Regression, Random Forest, XGBoost, and LightGBM models, logging parameters and outputs into SQLite MLflow backend (`mlflow.db`).
   - Save global SHAP explanation charts.
3. **Run Live Simulation**:
   ```bash
   python simulate_production.py
   ```
4. **Launch FastAPI Web Server**:
   ```bash
   uvicorn api.main:app --reload --port 8000
   ```

### Option B: Docker Compose (PostgreSQL-backed)

To spin up a fully isolated, production-grade stack including the database, MLflow server, and FastAPI:

1. Build and boot services:
   ```bash
   docker-compose up --build
   ```
2. Once running:
   - **FastAPI Web Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
   - **MLflow Tracking Dashboard**: [http://localhost:5000/](http://localhost:5000/)

---

## 5. Feature Engineering Details

The framework uses transaction timestamps to build leakage-free customer features:
* **Observation Window**: Transactions from Dec 1, 2010 to Sep 30, 2011 are used to compute predictors.
* **Target Label Window**: Transactions from Oct 1, 2011 to Dec 9, 2011 are used to establish ground truth:
  $$\text{Churn} = \begin{cases} 1 & \text{if customer had purchases in observation window but } 0 \text{ in label window} \\ 0 & \text{otherwise} \end{cases}$$

### Engineered Predictors
- `Tenure`: Days between the customer's first purchase and the cutoff date.
- `Frequency`: Number of unique invoices.
- `Monetary`: Net spend (gross purchases minus returned/cancelled orders).
- `MonthlyCharges`: Net spend normalized by tenure months.
- `ComplaintFreq`: Total returned/cancelled invoices.
- `Satisfaction`: $1 - (\text{Returned Invoices} / \text{Total Invoices})$.
- `CHI`: Weighted sum of min-max scaled Engagement (Frequency), Usage (Quantity), Payments (Monetary), and Satisfaction.

---

## 6. Live API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | `GET` | Health status checks. |
| `/predict` | `POST` | Computes XGB, LGBM, and Ensemble probability, saves local SHAP feature drivers, logs transaction metadata to database. |
| `/batch_predict` | `POST` | Predicts churn risk scores for multiple customer feature vectors. |
| `/model_metrics` | `GET` | Returns active ensemble weights, model thresholds, and metadata. |
| `/drift_status` | `GET` | Checks live feature distributions against baseline tables, outputs PSI metrics, and triggers response strategies (retraining). |
| `/feedback` | `POST` | Closed-loop endpoint. Submits true customer outcomes, re-evaluates models accuracy, and recalibrates ensemble weights. |

---

## 7. Mathematical Verification Logs (Simulation Output)

### Closed-Loop Dynamic Weighting
When production ground-truth labels are posted, the relative ensemble weights shift dynamically according to relative model accuracy:
* **Initial Configuration**: XGBoost Weight: `0.500`, LightGBM Weight: `0.500`
* **On 20th Feedback Entry**: XGBoost Weight: `0.4970`, LightGBM Weight: `0.5030`
* **On 25th Feedback Entry**: XGBoost Weight: `0.4980`, LightGBM Weight: `0.5020`

### Drift Mitigation Diagnostic
Under a simulated service outage (a severe spike in complaints, drop in satisfaction to zero, and price changes), the live drift check yields the following diagnostic:
```json
{
  "status": "SUCCESS",
  "overall_psi": 1.2058,
  "drift_status": "LARGE",
  "feature_psis": {
    "Tenure": 8.1134,
    "TotalCharges": 0.4141,
    "MonthlyCharges": 0.2679,
    "ComplaintFreq": 0.2235,
    "Satisfaction": 0.0642,
    "Engagement": 0.4285,
    "Usage": 0.4509,
    "Payments": 0.4141,
    "CHI": 0.4759
  },
  "action_taken": "Retrained models and logged to MLflow"
}
```
As overall PSI ($1.2058$) exceeded the $0.25$ retraining threshold, the system re-fitted all base classifiers on updated data, logged the fresh runs to MLflow, hot-reloaded the estimators, and updated weights.
#   R e s e a r c h _ p 1  
 #   R e s e a r c h _ p 1  
 