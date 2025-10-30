# Surveillance Agent Setup Guide

## Project Structure

```
surveillance-agent/
├── database.py                 # SQLAlchemy models & database config
├── gvl_core.py                # GVL pipeline (mockable)
├── semantic_clustering.py     # Dynamic clustering module
├── historical_analysis.py     # Baseline & trend analysis
├── anomaly_detection.py       # Anomaly detection from descriptions
├── surveillance_agent.py      # Main agent orchestration (LangGraph)
├── main.py                    # FastAPI backend
├── test_features.py           # Independent feature tests
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variables template
└── README.md                  # Documentation
```

## Installation

### 1. Clone and Setup

```bash
git clone <repo-url> surveillance-agent
cd surveillance-agent
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment

Copy `.env.example` to `.env` and update values:

```bash
cp .env.example .env
```

**.env** file:
```
# Database
DATABASE_URL=sqlite:///./surveillance_agent.db
# For PostgreSQL: postgresql://user:password@localhost/dbname

# LLM Configuration
OPENAI_API_KEY=your_key_here
MODEL_NAME=gpt-4o-mini

# Server
FASTAPI_HOST=0.0.0.0
FASTAPI_PORT=8000

# Mode (set to True to test without compute resources)
MOCK_MODE=True
```

### 5. Initialize Database

```bash
python -c "from database import init_db; init_db()"
```

## Running the Application

### Start the FastAPI Server

```bash
python main.py

# Or with uvicorn directly
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at: `http://localhost:8000`

API documentation: `http://localhost:8000/docs` (Swagger UI)

### Run Feature Tests

In a separate terminal:

```bash
python test_features.py
```

This will run independent tests for:
1. Health check
2. Semantic clustering
3. Anomaly detection
4. Historical baseline synthesis
5. Full analysis workflow
6. History retrieval
7. All monitored locations

## API Endpoints

### Core Analysis
- `POST /api/analyze` - Run full analysis on an image
- `POST /api/upload` - Upload satellite image

### History & Data
- `GET /api/history/{location_id}` - Get analysis history for a location
- `GET /api/record/{record_id}` - Get detailed record
- `GET /api/locations` - Get all monitored locations

### Feature Testing (test independently without full pipeline)
- `POST /api/test/clustering` - Test semantic clustering
- `POST /api/test/anomaly-detection` - Test anomaly detection
- `POST /api/test/baseline-synthesis` - Test historical baseline

### Health
- `GET /` - Root/health check
- `GET /health` - Explicit health check

## Usage Examples

### 1. Test Semantic Clustering (Independent)

```bash
curl -X POST "http://localhost:8000/api/test/clustering" \
  -H "Content-Type: application/json" \
  -d '{
    "classes": ["agricultural", "residential", "commercial", "industrial", "forest", "water", "military"],
    "mock_mode": true
  }'
```

### 2. Test Anomaly Detection (Independent)

```bash
curl -X POST "http://localhost:8000/api/test/anomaly-detection" \
  -H "Content-Type: application/json" \
  -d '{
    "description": "A residential area with new construction and military vehicles",
    "expected_classification": "residential",
    "geo_context": {"lat": 35.5, "lon": -120.3, "zone": "Zone_A"},
    "mock_mode": true
  }'
```

### 3. Run Full Analysis (Mock Mode)

```bash
curl -X POST "http://localhost:8000/api/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "image_path": "/path/to/image.tif",
    "location_id": "SURV_AREA_001",
    "classes": ["residential", "commercial", "industrial"],
    "geo_context": {"lat": 35.123, "lon": -118.456, "zone": "Zone_Alpha"},
    "temporal_context": "2024-10-15T14:30:00",
    "mock_mode": true
  }'
```

### 4. Get Location History

```bash
curl "http://localhost:8000/api/history/SURV_AREA_001"
```

## Mock Mode vs Real Mode

### Mock Mode (`mock_mode=True`)
- Uses simulated data for all LLM calls
- No API keys required
- Perfect for testing workflow logic
- Fast execution
- No compute requirements

**Set in requests or environment:**
```python
# In request
{"mock_mode": True}

# In .env
MOCK_MODE=True
```

### Real Mode (`mock_mode=False`)
- Uses actual OpenAI API calls
- Requires `OPENAI_API_KEY` in `.env`
- Real vLLM and LLM classification
- Requires compute (GPU recommended for vLLM)
- Production-grade results

To enable real mode once you have compute resources, switch `mock_mode=False` in requests or update `.env`.

## Testing Individual Features Without Full Pipeline

Since you don't have full compute resources yet, test features independently:

### 1. Semantic Clustering
```bash
python -c "
from semantic_clustering import SemanticClusterer
clusterer = SemanticClusterer(mock_mode=True)
classes = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l']
print(clusterer.cluster_classes(classes))
"
```

### 2. Anomaly Detection
```bash
python -c "
from anomaly_detection import AnomalyDetector
detector = AnomalyDetector(mock_mode=True)
result = detector.detect_anomalies(
    'A residential area with military fortifications',
    'residential'
)
print(result)
"
```

### 3. Historical Analysis
```bash
python -c "
from database import SessionLocal, init_db
from historical_analysis import HistoricalAnalyzer

init_db()
db = SessionLocal()
analyzer = HistoricalAnalyzer(mock_mode=True)

# This will show what happens when history exists or not
baseline = analyzer.synthesize_baseline([], 'TEST_LOC')
print(baseline)
"
```

## Deployment to Production

### Using Docker

Create `Dockerfile`:
```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:
```bash
docker build -t surveillance-agent .
docker run -p 8000:8000 --env-file .env surveillance-agent
```

### Using PostgreSQL (Recommended for Production)

Update `.env`:
```
DATABASE_URL=postgresql://user:password@localhost:5432/surveillance_db
```

No code changes needed - SQLAlchemy handles the switch.

## Troubleshooting

### Issue: "No module named 'X'"
Solution: Ensure virtual environment is activated and run `pip install -r requirements.txt`

### Issue: "Database locked" (SQLite)
Solution: This is normal with SQLite. For production, use PostgreSQL.

### Issue: API returns 500 error
Solution: Check server logs - common causes are missing .env variables or LangChain initialization issues.

### Issue: Mock mode not working
Solution: Ensure `mock_mode=True` is set in request or .env file.

## Architecture Overview

```
User Request
    ↓
FastAPI Endpoint
    ↓
SurveillanceAgent (LangGraph)
    ├→ Check Clustering
    ├→ Retrieve History
    ├→ Analyze Image (GVL)
    ├→ Detect Anomalies
    ├→ Compare with Baseline
    ├→ Finalize
    └→ Save to Database
    ↓
JSON Response
```

Each node can be tested independently via the `/api/test/*` endpoints.

## Next Steps

1. Start with mock mode to verify all features work
2. Test independent features via `/api/test/*` endpoints
3. Once you have compute resources, set `mock_mode=False`
4. Integrate with real vLLM and LLM models
5. Deploy to production with PostgreSQL backend

## Support

For issues or questions, check:
- Server logs for detailed errors
- API docs at `/docs` endpoint
- Test output from `test_features.py`