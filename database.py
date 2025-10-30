# database.py
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import os

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./surveillance_agent.db")

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class AnalysisRecord(Base):
    __tablename__ = "analysis_records"
    
    id = Column(Integer, primary_key=True, index=True)
    location_id = Column(String, index=True)  # geo-context identifier
    timestamp = Column(DateTime, default=datetime.utcnow)
    image_path = Column(String)
    
    # vLLM outputs
    raw_description = Column(Text)
    
    # Classification results
    classification_label = Column(String)
    meta_class = Column(String, nullable=True)
    confidence_score = Column(Float, nullable=True)
    
    # Anomaly detection
    detected_anomalies = Column(JSON, nullable=True)  # List of anomaly strings
    
    # Metadata
    geo_context = Column(JSON)  # {"lat": x, "lon": y, "zone": "..."}
    temporal_context = Column(String, nullable=True)
    
    # Full analysis
    trend_summary = Column(Text, nullable=True)
    comparative_report = Column(Text, nullable=True)
    
    # System flags
    used_clip_fallback = Column(Integer, default=0)  # Boolean
    requires_manual_review = Column(Integer, default=0)
    alert_level = Column(String, default="nominal")  # nominal, low, medium, high


class ClusteringCache(Base):
    __tablename__ = "clustering_cache"
    
    id = Column(Integer, primary_key=True, index=True)
    class_list_hash = Column(String, unique=True, index=True)
    meta_classes = Column(JSON)  # Hierarchical structure
    created_at = Column(DateTime, default=datetime.utcnow)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    Base.metadata.create_all(bind=engine)