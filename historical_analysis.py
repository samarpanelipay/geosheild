# historical_analysis.py
"""
Historical memory and trend analysis using LangChain
"""
from typing import List, Dict, Optional
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from datetime import datetime
from sqlalchemy.orm import Session
from database import AnalysisRecord

class HistoricalAnalyzer:
    def __init__(self, mock_mode: bool = False, model_name: str = "gpt-4o-mini"):
        self.mock_mode = mock_mode
        if not mock_mode:
            self.llm = ChatOpenAI(model=model_name, temperature=0.3)
        
        self.baseline_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an analyst synthesizing historical surveillance data."),
            ("user", """Analyze the following {num_records} historical observations for location {location_id} and create a baseline summary.

Historical Records (oldest to newest):
{historical_data}

Provide a concise baseline summary covering:
1. Typical/dominant land use or classification
2. Any recurring patterns or seasonal variations
3. General trend direction (stable, developing, degrading)
4. Notable features consistently present

Baseline Summary:""")
        ])
        
        self.comparison_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an analyst comparing current observations against historical baselines."),
            ("user", """Compare the current observation against the historical baseline for this location.

BASELINE SUMMARY:
{baseline_summary}

CURRENT OBSERVATION:
- Timestamp: {current_timestamp}
- Description: {current_description}
- Classification: {current_classification}
- Detected Anomalies: {current_anomalies}

Provide a comparative analysis addressing:
1. Has the classification changed from baseline?
2. Does this represent a deviation or continuation of trends?
3. Are detected anomalies consistent with historical patterns?
4. What is the significance of this observation?
5. Recommended alert level (nominal/low/medium/high)

Analysis Report:""")
        ])
    
    def retrieve_history(
        self, 
        db: Session, 
        location_id: str, 
        limit: int = 5
    ) -> List[AnalysisRecord]:
        """Retrieve last N historical records for a location"""
        records = db.query(AnalysisRecord)\
            .filter(AnalysisRecord.location_id == location_id)\
            .order_by(AnalysisRecord.timestamp.desc())\
            .limit(limit)\
            .all()
        
        return list(reversed(records))  # Oldest first
    
    def synthesize_baseline(
        self, 
        historical_records: List[AnalysisRecord],
        location_id: str
    ) -> str:
        """Generate baseline summary from historical records"""
        if not historical_records:
            return "No historical baseline available. This is the first observation for this location."
        
        if self.mock_mode:
            return self._mock_baseline(historical_records, location_id)
        
        # Format historical data
        historical_data = []
        for i, record in enumerate(historical_records, 1):
            historical_data.append(
                f"Record {i} ({record.timestamp.strftime('%Y-%m-%d')}):\n"
                f"  Description: {record.raw_description}\n"
                f"  Classification: {record.classification_label}\n"
                f"  Anomalies: {record.detected_anomalies or 'None'}"
            )
        
        prompt = self.baseline_prompt.format_messages(
            num_records=len(historical_records),
            location_id=location_id,
            historical_data="\n\n".join(historical_data)
        )
        
        response = self.llm.invoke(prompt)
        return response.content
    
    def compare_with_baseline(
        self,
        baseline_summary: str,
        current_description: str,
        current_classification: str,
        current_anomalies: Optional[List[str]],
        current_timestamp: datetime
    ) -> Dict[str, str]:
        """
        Compare current observation with baseline
        Returns: {report: str, alert_level: str}
        """
        if self.mock_mode:
            return self._mock_comparison(baseline_summary, current_classification)
        
        prompt = self.comparison_prompt.format_messages(
            baseline_summary=baseline_summary,
            current_timestamp=current_timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            current_description=current_description,
            current_classification=current_classification,
            current_anomalies=", ".join(current_anomalies) if current_anomalies else "None"
        )
        
        response = self.llm.invoke(prompt)
        report = response.content
        
        # Extract alert level from report
        alert_level = self._extract_alert_level(report)
        
        return {
            "report": report,
            "alert_level": alert_level
        }
    
    def _extract_alert_level(self, report: str) -> str:
        """Extract alert level from analysis report"""
        report_lower = report.lower()
        
        if "high" in report_lower and "alert" in report_lower:
            return "high"
        elif "medium" in report_lower and "alert" in report_lower:
            return "medium"
        elif "low" in report_lower and "alert" in report_lower:
            return "low"
        else:
            return "nominal"
    
    def _mock_baseline(self, historical_records: List[AnalysisRecord], location_id: str) -> str:
        """Mock baseline for testing"""
        classifications = [r.classification_label for r in historical_records]
        most_common = max(set(classifications), key=classifications.count)
        
        return (
            f"Mock Baseline for {location_id}:\n"
            f"Based on {len(historical_records)} historical observations, "
            f"this location is predominantly classified as '{most_common}'. "
            f"The area shows stable characteristics with minimal variation over time."
        )
    
    def _mock_comparison(self, baseline_summary: str, current_classification: str) -> Dict[str, str]:
        """Mock comparison for testing"""
        return {
            "report": (
                f"Mock Comparative Analysis:\n"
                f"Current classification: {current_classification}\n"
                f"Baseline indicates stable conditions. "
                f"Current observation is consistent with historical patterns. "
                f"No significant deviations detected. "
                f"Recommended alert level: nominal"
            ),
            "alert_level": "nominal"
        }