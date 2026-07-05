from database import engine, init_db, SessionLocal, RawTransaction
from ingestion.extract import extract_data
from ingestion.validate import validate_data
import pandas as pd

def load_data():
    """Loads validated transaction records into database raw_transactions table."""
    # Initialize DB (creates tables if they don't exist)
    init_db()
    
    # Check if table already contains data
    session = SessionLocal()
    try:
        count = session.query(RawTransaction).count()
        if count > 0:
            print(f"Database raw_transactions table already has {count} records. Ingestion skipped.")
            return
    except Exception as e:
        print(f"Error checking DB records: {e}. Proceeding with fresh ingestion...")
    finally:
        session.close()

    print("Beginning raw transaction ingestion pipeline...")
    df_raw = extract_data()
    df_clean = validate_data(df_raw)
    
    # Load in chunks to save memory and avoid timeout
    print("Loading data into SQL database raw_transactions table...")
    df_clean.to_sql(
        name="raw_transactions",
        con=engine,
        if_exists="replace",
        index=False,
        chunksize=10000
    )
    print("Successfully loaded transactional data into SQL database!")

if __name__ == "__main__":
    load_data()
