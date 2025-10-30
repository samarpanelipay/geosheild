# anomaly_detection.py
"""
Text-based anomaly detection from vLLM descriptions
"""
from typing import List, Dict, Optional
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

class AnomalyDetectionResult(BaseModel):
    """Structure for anomaly detection results"""
    anomalies_detected: bool = Field(description="Whether any anomalies were detected")
    anomaly_list: List[str] = Field(description="List of detected anomalies")
    confidence: float = Field(description="Confidence score 0-1")
    explanation: str = Field(description="Brief explanation")

class AnomalyDetector:
    def __init__(self, mock_mode: bool = False, model_name: str = "gpt-4o-mini"):
        self.mock_mode = mock_mode
        if not mock_mode:
            self.llm = ChatOpenAI(model=model_name, temperature=0.2)
        
        self.detection_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert at detecting unusual or anomalous elements in satellite imagery descriptions.
Focus on identifying:
- New or unexpected structures/objects
- Signs of construction or demolition
- Unusual patterns or activities
- Environmental changes (deforestation, flooding, etc.)
- Military or security-related features
- Anything out of place for the described context"""),
            ("user", """Analyze this satellite image description for anomalies:

DESCRIPTION:
{description}

EXPECTED CLASSIFICATION: {expected_classification}
LOCATION CONTEXT: {geo_context}

Detect any unusual, unexpected, or potentially concerning elements.

Respond ONLY with valid JSON matching this structure:
{{
  "anomalies_detected": true/false,
  "anomaly_list": ["anomaly 1", "anomaly 2"],
  "confidence": 0.0-1.0,
  "explanation": "brief explanation"
}}

Your response:""")
        ])
        
        self.parser = JsonOutputParser(pydantic_object=AnomalyDetectionResult)
        
        # Keyword-based fallback patterns
        self.anomaly_keywords = [
            "unusual", "unexpected", "new construction", "demolished", "destroyed",
            "military", "fortification", "cleared area", "deforestation", "flooding",
            "excavation", "temporary structures", "tents", "vehicles clustered",
            "smoke", "fire", "damage", "debris", "earthworks", "trenches"
        ]
    
    def detect_anomalies(
        self,
        description: str,
        expected_classification: str,
        geo_context: Optional[Dict] = None
    ) -> Dict:
        """
        Detect anomalies in image description
        Returns: {anomalies_detected: bool, anomaly_list: List[str], confidence: float, explanation: str}
        """
        if self.mock_mode:
            return self._mock_detect(description)
        
        context_str = ""
        if geo_context:
            context_str = f"Zone: {geo_context.get('zone', 'unknown')}, Coordinates: ({geo_context.get('lat', 'N/A')}, {geo_context.get('lon', 'N/A')})"
        
        prompt = self.detection_prompt.format_messages(
            description=description,
            expected_classification=expected_classification,
            geo_context=context_str or "No context provided"
        )
        
        try:
            response = self.llm.invoke(prompt)
            result = self.parser.parse(response.content)
            return {
                "anomalies_detected": result["anomalies_detected"],
                "anomaly_list": result["anomaly_list"],
                "confidence": result["confidence"],
                "explanation": result["explanation"]
            }
        except Exception as e:
            print(f"Anomaly detection error: {e}")
            # Fallback to keyword detection
            return self._keyword_fallback_detect(description)
    
    def _keyword_fallback_detect(self, description: str) -> Dict:
        """Fallback keyword-based detection"""
        desc_lower = description.lower()
        found_anomalies = [
            keyword for keyword in self.anomaly_keywords 
            if keyword in desc_lower
        ]
        
        return {
            "anomalies_detected": len(found_anomalies) > 0,
            "anomaly_list": found_anomalies,
            "confidence": 0.6 if found_anomalies else 0.8,
            "explanation": "Keyword-based fallback detection" if found_anomalies else "No anomalies detected"
        }
    
    def _mock_detect(self, description: str) -> Dict:
        """Mock detection for testing"""
        desc_lower = description.lower()
        
        # Simple heuristic for testing
        mock_anomalies = []
        if "new" in desc_lower or "construction" in desc_lower:
            mock_anomalies.append("Possible new construction activity")
        if "military" in desc_lower or "fortified" in desc_lower:
            mock_anomalies.append("Potential military structures")
        if "cleared" in desc_lower or "deforestation" in desc_lower:
            mock_anomalies.append("Land clearing detected")
        
        return {
            "anomalies_detected": len(mock_anomalies) > 0,
            "anomaly_list": mock_anomalies,
            "confidence": 0.75,
            "explanation": "Mock detection based on keywords"
        }