# main.py (FastAPI server)
"""
FastAPI backend for Surveillance Agent
"""
from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict
from sqlalchemy.orm import Session
import os
import json
from datetime import datetime

from database import init_db, get_db, AnalysisRecord
from surveillance_agent import SurveillanceAgent

# Initialize FastAPI
app = FastAPI(
    title="Surveillance Agent API",
    description="AI-powered geospatial surveillance and monitoring system",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize database
init_db()

# Request/Response Models
class AnalysisRequest(BaseModel):
    image_path: str
    location_id: str
    classes: List[str]
    geo_context: Optional[Dict] = None
    temporal_context: Optional[str] = None
    mock_mode: bool = True

class AnalysisResponse(BaseModel):
    success: bool
    data: Optional[Dict] = None
    error: Optional[str] = None

class HistoryResponse(BaseModel):
    location_id: str
    records: List[Dict]
    total_count: int

# Startup event
@app.on_event("startup")
async def startup_event():
    print("🚀 Surveillance Agent API starting up...")
    print("📊 Database initialized")
    print("✅ Ready to receive requests")

# Health check
@app.get("/")
async def root():
    return {
        "message": "Surveillance Agent API",
        "status": "operational",
        "version": "1.0.0"
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

# Main analysis endpoint
@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_image(
    request: AnalysisRequest,
    db: Session = Depends(get_db)
):
    """
    Main endpoint to analyze a satellite image
    """
    try:
        # Create agent
        agent = SurveillanceAgent(db=db, mock_mode=request.mock_mode)
        
        # Run analysis
        result = agent.run(
            image_path=request.image_path,
            location_id=request.location_id,
            classes=request.classes,
            geo_context=request.geo_context,
            temporal_context=request.temporal_context
        )
        
        return AnalysisResponse(success=True, data=result)
    
    except Exception as e:
        return AnalysisResponse(
            success=False,
            error=str(e)
        )

# Upload image endpoint
@app.post("/api/upload")
async def upload_image(
    file: UploadFile = File(...),
    location_id: str = Form(...),
    db: Session = Depends(get_db)
):
    """
    Upload a satellite image for analysis
    """
    try:
        # Create uploads directory
        upload_dir = "uploads"
        os.makedirs(upload_dir, exist_ok=True)
        
        # Save file
        file_path = os.path.join(upload_dir, f"{location_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}")
        
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        return {
            "success": True,
            "file_path": file_path,
            "filename": file.filename,
            "location_id": location_id
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Get history for a location
@app.get("/api/history/{location_id}", response_model=HistoryResponse)
async def get_location_history(
    location_id: str,
    limit: int = 10,
    db: Session = Depends(get_db)
):
    """
    Retrieve analysis history for a specific location
    """
    try:
        records = db.query(AnalysisRecord)\
            .filter(AnalysisRecord.location_id == location_id)\
            .order_by(AnalysisRecord.timestamp.desc())\
            .limit(limit)\
            .all()
        
        record_list = []
        for record in records:
            record_list.append({
                "id": record.id,
                "timestamp": record.timestamp.isoformat(),
                "image_path": record.image_path,
                "classification": record.classification_label,
                "meta_class": record.meta_class,
                "confidence": record.confidence_score,
                "alert_level": record.alert_level,
                "anomalies": record.detected_anomalies,
                "requires_review": bool(record.requires_manual_review)
            })
        
        return HistoryResponse(
            location_id=location_id,
            records=record_list,
            total_count=len(record_list)
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Get detailed analysis record
@app.get("/api/record/{record_id}")
async def get_analysis_record(
    record_id: int,
    db: Session = Depends(get_db)
):
    """
    Get detailed information for a specific analysis record
    """
    record = db.query(AnalysisRecord).filter(AnalysisRecord.id == record_id).first()
    
    if not record:
        raise HTTPException(status_code=404, detail="Record not found")
    
    return {
        "id": record.id,
        "location_id": record.location_id,
        "timestamp": record.timestamp.isoformat(),
        "image_path": record.image_path,
        "description": record.raw_description,
        "classification": {
            "label": record.classification_label,
            "meta_class": record.meta_class,
            "confidence": record.confidence_score
        },
        "anomalies": {
            "detected": bool(record.detected_anomalies),
            "list": record.detected_anomalies or []
        },
        "analysis": {
            "baseline_summary": record.trend_summary,
            "comparative_report": record.comparative_report
        },
        "metadata": {
            "geo_context": record.geo_context,
            "temporal_context": record.temporal_context
        },
        "flags": {
            "used_clip_fallback": bool(record.used_clip_fallback),
            "requires_manual_review": bool(record.requires_manual_review),
            "alert_level": record.alert_level
        }
    }

# Get all locations
@app.get("/api/locations")
async def get_all_locations(db: Session = Depends(get_db)):
    """
    Get list of all monitored locations
    """
    locations = db.query(AnalysisRecord.location_id)\
        .distinct()\
        .all()
    
    location_list = []
    for loc in locations:
        location_id = loc[0]
        latest_record = db.query(AnalysisRecord)\
            .filter(AnalysisRecord.location_id == location_id)\
            .order_by(AnalysisRecord.timestamp.desc())\
            .first()
        
        if latest_record:
            location_list.append({
                "location_id": location_id,
                "last_updated": latest_record.timestamp.isoformat(),
                "last_classification": latest_record.classification_label,
                "alert_level": latest_record.alert_level,
                "geo_context": latest_record.geo_context
            })
    
    return {"locations": location_list, "total": len(location_list)}

# Test individual features
@app.post("/api/test/clustering")
async def test_clustering(
    classes: List[str],
    mock_mode: bool = True,
    db: Session = Depends(get_db)
):
    """
    Test the semantic clustering feature independently
    """
    from semantic_clustering import SemanticClusterer
    
    clusterer = SemanticClusterer(mock_mode=mock_mode)
    
    if clusterer.should_cluster(classes):
        meta_classes = clusterer.cluster_classes(classes)
        return {
            "clustering_needed": True,
            "original_count": len(classes),
            "meta_class_count": len(meta_classes),
            "meta_classes": meta_classes
        }
    else:
        return {
            "clustering_needed": False,
            "message": f"Only {len(classes)} classes - no clustering needed"
        }

@app.post("/api/test/anomaly-detection")
async def test_anomaly_detection(
    description: str,
    expected_classification: str,
    geo_context: Optional[Dict] = None,
    mock_mode: bool = True
):
    """
    Test the anomaly detection feature independently
    """
    from anomaly_detection import AnomalyDetector
    
    detector = AnomalyDetector(mock_mode=mock_mode)
    result = detector.detect_anomalies(description, expected_classification, geo_context)
    
    return result

@app.post("/api/test/baseline-synthesis")
async def test_baseline_synthesis(
    location_id: str,
    limit: int = 5,
    mock_mode: bool = True,
    db: Session = Depends(get_db)
):
    """
    Test the historical baseline synthesis independently
    """
    from historical_analysis import HistoricalAnalyzer
    
    analyzer = HistoricalAnalyzer(mock_mode=mock_mode)
    records = analyzer.retrieve_history(db, location_id, limit)
    
    if records:
        baseline = analyzer.synthesize_baseline(records, location_id)
        return {
            "location_id": location_id,
            "records_found": len(records),
            "baseline_summary": baseline
        }
    else:
        return {
            "location_id": location_id,
            "records_found": 0,
            "message": "No historical data found"
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)