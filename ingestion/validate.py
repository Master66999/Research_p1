import pandas as pd

def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans and validates the dataset schema.
    - Dropping missing CustomerID.
    - Ensuring correct datatypes.
    - Validating columns and structures.
    """
    print("Validating raw data...")
    
    # Required columns check
    required_cols = ['InvoiceNo', 'StockCode', 'Description', 'Quantity', 'InvoiceDate', 'UnitPrice', 'CustomerID', 'Country']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
            
    initial_len = len(df)
    
    # 1. Clean missing CustomerIDs
    df = df.dropna(subset=['CustomerID'])
    cleaned_cust = initial_len - len(df)
    print(f"Dropped {cleaned_cust} transactions with missing CustomerID.")
    
    # 2. Type conversions
    df['CustomerID'] = df['CustomerID'].astype(float)
    df['Quantity'] = df['Quantity'].astype(int)
    df['UnitPrice'] = df['UnitPrice'].astype(float)
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['InvoiceNo'] = df['InvoiceNo'].astype(str).str.strip()
    df['StockCode'] = df['StockCode'].astype(str).str.strip()
    df['Description'] = df['Description'].fillna("").astype(str).str.strip()
    df['Country'] = df['Country'].astype(str).str.strip()
    
    # 3. Deduplicate
    before_dedup = len(df)
    df = df.drop_duplicates()
    dedup_count = before_dedup - len(df)
    print(f"Dropped {dedup_count} duplicate transaction records.")
    
    # 4. Logical assertions
    # UnitPrice should be non-negative
    df = df[df['UnitPrice'] >= 0]
    
    # Return invoices starts with 'C' and should have negative quantity
    # We will flag invalid returns if quantity is positive but starts with 'C'
    invalid_returns = df[(df['InvoiceNo'].str.startswith('C', na=False)) & (df['Quantity'] >= 0)]
    if len(invalid_returns) > 0:
        print(f"Warning: Found {len(invalid_returns)} invoices starting with 'C' but having non-negative quantity. Cleaning them...")
        df = df[~((df['InvoiceNo'].str.startswith('C', na=False)) & (df['Quantity'] >= 0))]
        
    print(f"Validation successful. Final count: {len(df)} transactions.")
    return df

if __name__ == "__main__":
    from extract import extract_data
    df = extract_data()
    validate_data(df)
