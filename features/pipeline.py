import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from config import DATABASE_URL, CUTOFF_DATE
from database import init_db, CustomerFeature, SessionLocal
from sklearn.preprocessing import MinMaxScaler

def run_feature_pipeline():
    print(f"Running Feature Engineering Pipeline using Cutoff Date: {CUTOFF_DATE}...")
    engine = create_engine(DATABASE_URL)
    
    # 1. Load raw transactions from DB
    df = pd.read_sql("SELECT * FROM raw_transactions", con=engine)
    if len(df) == 0:
        raise ValueError("No transaction data found in database. Run ingestion first.")
        
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    
    # Define observation and target windows
    cutoff = pd.to_datetime(CUTOFF_DATE)
    
    # 2. Extract transactions in observation window
    obs_df = df[df['InvoiceDate'] < cutoff].copy()
    
    # Extract transactions in target window (for churn labeling)
    target_df = df[df['InvoiceDate'] >= cutoff].copy()
    
    # Customers present in observation window
    obs_customers = obs_df['CustomerID'].unique()
    print(f"Number of unique customers in observation window: {len(obs_customers)}")
    
    # Calculate spend for each line item (Quantity * UnitPrice)
    obs_df['LineTotal'] = obs_df['Quantity'] * obs_df['UnitPrice']
    
    # Split into normal purchases and returns (InvoiceNo starting with C)
    obs_df['IsReturn'] = obs_df['InvoiceNo'].str.startswith('C', na=False)
    
    # Aggregate at Customer level
    # We will build features using a groupby
    cust_groups = obs_df.groupby('CustomerID')
    
    features = pd.DataFrame(index=obs_customers)
    
    # Tenure: Days between first purchase and cutoff date
    first_purchase = cust_groups['InvoiceDate'].min()
    features['Tenure'] = (cutoff - first_purchase).dt.days
    
    # Frequency (Engagement score raw): Number of unique invoices
    # Note: excluding returns when calculating engagement or keeping them? Keeping unique invoices.
    features['Engagement_raw'] = cust_groups['InvoiceNo'].nunique()
    
    # Usage score raw: Total quantity purchased (only positive quantities to represent product consumption)
    features['Usage_raw'] = obs_df[obs_df['Quantity'] > 0].groupby('CustomerID')['Quantity'].sum()
    features['Usage_raw'] = features['Usage_raw'].fillna(0)
    
    # Payments score raw: Total monetary spend (net of returns)
    features['Payments_raw'] = cust_groups['LineTotal'].sum()
    # Handle negative total payments (edge cases due to returns)
    features['Payments_raw'] = features['Payments_raw'].clip(lower=0)
    
    # Complaint frequency: Number of returned/cancelled invoices
    features['ComplaintFreq'] = obs_df[obs_df['IsReturn']].groupby('CustomerID')['InvoiceNo'].nunique()
    features['ComplaintFreq'] = features['ComplaintFreq'].fillna(0)
    
    # Satisfaction score raw: 1 - Return Rate (returned invoices / total invoices)
    total_invoices = cust_groups['InvoiceNo'].nunique()
    returned_invoices = obs_df[obs_df['IsReturn']].groupby('CustomerID')['InvoiceNo'].nunique().fillna(0)
    features['Satisfaction_raw'] = 1.0 - (returned_invoices / total_invoices).fillna(0)
    
    # Monthly charges: Total charges / (Tenure in months)
    # Clamp tenure months to min 1 to avoid division by zero
    tenure_months = (features['Tenure'] / 30.0).clip(lower=1.0)
    features['MonthlyCharges'] = features['Payments_raw'] / tenure_months
    features['TotalCharges'] = features['Payments_raw']
    
    # 3. Normalize elements for Customer Health Index (CHI)
    scaler = MinMaxScaler()
    
    # We scale variables to [0, 1] range
    cols_to_scale = ['Engagement_raw', 'Usage_raw', 'Payments_raw', 'Satisfaction_raw']
    scaled_features = pd.DataFrame(
        scaler.fit_transform(features[cols_to_scale]),
        columns=['Engagement', 'Usage', 'Payments', 'Satisfaction'],
        index=features.index
    )
    
    features = pd.concat([features, scaled_features], axis=1)
    
    # Compute CHI:
    # CHI = 0.30 * Engagement + 0.30 * Usage + 0.20 * Payments + 0.20 * Satisfaction
    features['CHI'] = (
        0.30 * features['Engagement'] + 
        0.30 * features['Usage'] + 
        0.20 * features['Payments'] + 
        0.20 * features['Satisfaction']
    )
    
    # 4. Target Labeling (Churn)
    # A customer is churned (1) if they did not make any purchase in the target window
    active_in_target = target_df['CustomerID'].unique()
    features['Churn'] = 1
    features.loc[features.index.isin(active_in_target), 'Churn'] = 0
    
    # Print churn statistics
    churn_counts = features['Churn'].value_counts()
    print(f"Churn rate: {churn_counts.get(1, 0) / len(features) * 100:.2f}% (Churned: {churn_counts.get(1, 0)}, Active: {churn_counts.get(0, 0)})")
    
    # Clean up structure for saving
    features = features.reset_index().rename(columns={'index': 'CustomerID'})
    
    # Drop raw scaling columns to keep DB clean
    cols_to_save = [
        'CustomerID', 'Tenure', 'TotalCharges', 'MonthlyCharges', 
        'ComplaintFreq', 'Satisfaction', 'Engagement', 'Usage', 
        'Payments', 'CHI', 'Churn'
    ]
    
    df_save = features[cols_to_save].copy()
    
    # Write to database (replace if exists)
    init_db()
    print("Saving engineered features to customer_features table...")
    df_save.to_sql(
        name="customer_features",
        con=engine,
        if_exists="replace",
        index=False
    )
    print("Feature engineering successfully completed and loaded to database!")
    return df_save

if __name__ == "__main__":
    run_feature_pipeline()
