import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from config import DATABASE_URL
from pathlib import Path

def run_eda():
    print("Running Exploratory Data Analysis (EDA) on raw transactions database...")
    engine = create_engine(DATABASE_URL)
    
    # Load raw transactions from DB
    df = pd.read_sql("SELECT * FROM raw_transactions", con=engine)
    if len(df) == 0:
        print("Database is empty. Please run ingestion first.")
        return
        
    # 1. Basic Stats
    num_rows = len(df)
    num_customers = df['CustomerID'].nunique()
    num_invoices = df['InvoiceNo'].nunique()
    total_spend = (df['Quantity'] * df['UnitPrice']).sum()
    
    # 2. Missing Values Analysis
    missing_stats = df.isnull().sum()
    missing_percent = (missing_stats / num_rows) * 100
    missing_df = pd.DataFrame({'Missing Count': missing_stats, 'Percentage (%)': missing_percent})
    
    # 3. Cancelled Orders & Returns
    # Returns have InvoiceNo starting with 'C'
    returns = df[df['InvoiceNo'].str.startswith('C', na=False)]
    num_returns = len(returns)
    pct_returns = (num_returns / num_rows) * 100
    
    # 4. Outlier Analysis (Quantity & UnitPrice)
    quant_desc = df['Quantity'].describe()
    price_desc = df['UnitPrice'].describe()
    
    # Group by customer to see churn approximation
    # Let's see the purchase counts per country
    top_countries = df['Country'].value_counts().head(5)
    
    # Generate the Markdown EDA Report
    report_path = Path("C:/Users/lawan/.gemini/antigravity-ide/brain/e80608fa-5c70-4e96-8a62-a89da798576a/eda_report.md")
    
    report_content = f"""# Exploratory Data Analysis (EDA) Report

## 1. High-Level Dataset Summary
- **Total Ingested Transactions**: {num_rows:,}
- **Unique Customers (with valid ID)**: {num_customers:,}
- **Unique Invoices**: {num_invoices:,}
- **Total Gross Revenue**: ${total_spend:,.2f}

## 2. Ingested Columns and Missingness
All transactions loaded into the PostgreSQL/SQLite `raw_transactions` table have had null CustomerIDs filtered out for customer analytics.

| Column | Missing Count | Percentage (%) |
|---|---|---|
"""
    for col, row in missing_df.iterrows():
        report_content += f"| {col} | {row['Missing Count']:,} | {row['Percentage (%)']:.2f}% |\n"
        
    report_content += f"""
## 3. Order Returns and Cancellations
- **Number of returned transactions (starts with 'C')**: {num_returns:,} ({pct_returns:.2f}%)
- Returned transactions contain negative quantities and indicate potential customer dissatisfaction.

## 4. Transaction Outliers (Distribution)
We analyzed the distributions of quantity and unit price:

### Quantity Summary
- **Minimum**: {quant_desc['min']:,} (indicates large returns/cancellations)
- **25% Quantile**: {quant_desc['25%']:,}
- **Median (50%)**: {quant_desc['50%']:,}
- **75% Quantile**: {quant_desc['75%']:,}
- **Maximum**: {quant_desc['max']:,}

### Unit Price Summary
- **Minimum**: ${price_desc['min']:,.2f}
- **Median**: ${price_desc['50%']:,.2f}
- **Maximum**: ${price_desc['max']:,.2f}

## 5. Geographical Distribution (Top 5 Countries)
"""
    for country, count in top_countries.items():
        pct = (count / num_rows) * 100
        report_content += f"- **{country}**: {count:,} transactions ({pct:.2f}%)\n"
        
    # Write to target
    report_path.write_text(report_content, encoding="utf-8")
    print(f"EDA Report successfully generated and written to {report_path}")

if __name__ == "__main__":
    run_eda()
