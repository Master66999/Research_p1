from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from config import DATABASE_URL

Base = declarative_base()

class RawTransaction(Base):
    __tablename__ = "raw_transactions"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    InvoiceNo = Column(String(50), index=True)
    StockCode = Column(String(50))
    Description = Column(String(255), nullable=True)
    Quantity = Column(Integer)
    InvoiceDate = Column(DateTime)
    UnitPrice = Column(Float)
    CustomerID = Column(Float, nullable=True, index=True)
    Country = Column(String(100))

class CustomerFeature(Base):
    __tablename__ = "customer_features"
    
    CustomerID = Column(Float, primary_key=True)
    Recency = Column(Float)
    Frequency = Column(Float)
    Monetary = Column(Float)
    ReturnRate = Column(Float)
    Satisfaction = Column(Float)
    Engagement = Column(Float)
    Usage = Column(Float)
    Payments = Column(Float)
    CHI = Column(Float)
    Churn = Column(Integer)

class ModelMonitoring(Base):
    __tablename__ = "model_monitoring"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    CustomerID = Column(Float, index=True)
    PredictionTime = Column(DateTime, index=True)
    PredictionXGB = Column(Float)
    PredictionLGBM = Column(Float)
    PredictionEnsemble = Column(Float)
    WeightXGB = Column(Float)
    WeightLGBM = Column(Float)
    ActualChurn = Column(Integer, nullable=True)
    PSI_Value = Column(Float, nullable=True)
    DriftStatus = Column(String(50), nullable=True)

# Create database engine
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def init_db():
    Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
