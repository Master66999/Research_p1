import pandas as pd
from config import DATASET_PATH

def extract_data():
    """Reads raw Excel file and returns a pandas DataFrame."""
    print(f"Extracting raw data from {DATASET_PATH}...")
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at: {DATASET_PATH}")
    
    # Load raw excel spreadsheet
    df = pd.read_excel(DATASET_PATH)
    print(f"Extraction successful. Shape: {df.shape}")
    return df

if __name__ == "__main__":
    df = extract_data()
    print(df.head())
