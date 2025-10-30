# surveillance_agent.py
"""
Main surveillance agent orchestrating all modules
"""
from typing import Dict, List, Optional, TypedDict, Annotated
from langgraph.graph import StateGraph, END
from datetime import datetime
from sqlalchemy.orm import Session

from gvl_core import GVLPipeline
from semantic_clustering import SemanticClusterer
from historical_analysis import HistoricalAnalyzer
from anomaly_detection import AnomalyDetector
from database import AnalysisRecord, ClusteringCache

class AgentState(TypedDict):
    """State passed through the agent workflow"""
    # Input
    image_path: str
    location_id: str
    geo_context: Optional[Dict]
    temporal_context: Optional[str]
    classes: List[str]
    
    # Intermediate state
    meta_classes: Optional[Dict]
    effective_classes: List[str]  # Either original or meta-class names
    
    # Analysis results
    raw_description: str
    classification_label: str
    confidence_score: float
    used_clip_fallback: bool
    
    # Anomaly detection
    anomalies_detected: bool
    anomaly_list: List[str]
    
    # Historical context
    historical_records: List[AnalysisRecord]
    baseline_summary: str
    comparative_report: str
    alert_level: str
    
    # Final output
    requires_manual_review: bool
    status: str
    previous_image_path: Optional[str]

class SurveillanceAgent:
    def __init__(self, db: Session, mock_mode: bool = True):
        self.db = db
        self.mock_mode = mock_mode
        
        # Initialize all modules
        self.gvl = GVLPipeline(mock_mode=mock_mode)
        self.clusterer = SemanticClusterer(mock_mode=mock_mode)
        self.historian = HistoricalAnalyzer(mock_mode=mock_mode)
        self.anomaly_detector = AnomalyDetector(mock_mode=mock_mode)
        
        # Build workflow graph
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("check_clustering", self.check_clustering_node)
        workflow.add_node("retrieve_history", self.retrieve_history_node)
        workflow.add_node("analyze_image", self.analyze_image_node)
        workflow.add_node("detect_anomalies", self.detect_anomalies_node)
        workflow.add_node("compare_with_baseline", self.compare_baseline_node)
        workflow.add_node("finalize", self.finalize_node)
        workflow.add_node("save_to_db", self.save_to_db_node)
        
        # Define edges
        workflow.set_entry_point("check_clustering")
        workflow.add_edge("check_clustering", "retrieve_history")
        workflow.add_edge("retrieve_history", "analyze_image")
        workflow.add_edge("analyze_image", "detect_anomalies")
        workflow.add_edge("detect_anomalies", "compare_with_baseline")
        workflow.add_edge("compare_with_baseline", "finalize")
        workflow.add_edge("finalize", "save_to_db")
        workflow.add_edge("save_to_db", END)
        
        return workflow.compile()
    
    def check_clustering_node(self, state: AgentState) -> AgentState:
        """Step 1: Check if clustering is needed"""
        print(f"[Step 1] Checking if clustering needed for {len(state['classes'])} classes...")
        
        if self.clusterer.should_cluster(state['classes']):
            print(f"  → Clustering enabled (>{10} classes)")
            
            # Check cache
            class_hash = self.clusterer.compute_hash(state['classes'])
            cached = self.db.query(ClusteringCache).filter_by(class_list_hash=class_hash).first()
            
            if cached:
                print(f"  → Using cached clustering")
                state['meta_classes'] = cached.meta_classes
            else:
                print(f"  → Generating new clustering...")
                meta_classes = self.clusterer.cluster_classes(state['classes'])
                state['meta_classes'] = meta_classes
                
                # Cache it
                cache_entry = ClusteringCache(
                    class_list_hash=class_hash,
                    meta_classes=meta_classes
                )
                self.db.add(cache_entry)
                self.db.commit()
            
            state['effective_classes'] = list(state['meta_classes'].keys())
        else:
            print(f"  → No clustering needed")
            state['meta_classes'] = None
            state['effective_classes'] = state['classes']
        
        return state
    
    def retrieve_history_node(self, state: AgentState) -> AgentState:
        """Step 2: Retrieve and synthesize historical data"""
        print(f"[Step 2] Retrieving history for location {state['location_id']}...")
        
        historical_records = self.historian.retrieve_history(
            self.db, 
            state['location_id'], 
            limit=5
        )
        
        state['historical_records'] = historical_records
        
        if historical_records:
            print(f"  → Found {len(historical_records)} historical records")
            state['previous_image_path'] = historical_records[-1].image_path
            
            baseline = self.historian.synthesize_baseline(
                historical_records,
                state['location_id']
            )
            state['baseline_summary'] = baseline
        else:
            print(f"  → No historical data found")
            state['baseline_summary'] = "No historical baseline available."
            state['previous_image_path'] = None
        
        return state
    
    def analyze_image_node(self, state: AgentState) -> AgentState:
        """Step 3: Run GVL analysis"""
        print(f"[Step 3] Analyzing image with GVL pipeline...")
        
        # Stage 1: vLLM description
        description = self.gvl.describe_image(
            state['image_path'],
            geo_context=state['geo_context'],
            temporal_context=state['temporal_context'],
            classes=state['classes'] if len(state['classes']) <= 10 else None
        )
        state['raw_description'] = description
        print(f"  → Description: {description[:100]}...")
        
        # Stage 2: Classification
        label, confidence, used_fallback = self.gvl.classify_description(
            description,
            state['effective_classes'],
            meta_classes=state['meta_classes']
        )
        
        state['classification_label'] = label
        state['confidence_score'] = confidence
        state['used_clip_fallback'] = used_fallback
        
        print(f"  → Classification: {label} (confidence: {confidence:.2f})")
        if used_fallback:
            print(f"  → ⚠️  Used CLIP fallback")
        
        return state
    
    def detect_anomalies_node(self, state: AgentState) -> AgentState:
        """Step 4: Detect anomalies"""
        print(f"[Step 4] Detecting anomalies...")
        
        anomaly_result = self.anomaly_detector.detect_anomalies(
            state['raw_description'],
            state['classification_label'],
            state['geo_context']
        )
        
        state['anomalies_detected'] = anomaly_result['anomalies_detected']
        state['anomaly_list'] = anomaly_result['anomaly_list']
        
        if state['anomalies_detected']:
            print(f"  → ⚠️  Anomalies detected: {anomaly_result['anomaly_list']}")
        else:
            print(f"  → No anomalies detected")
        
        return state
    
    def compare_baseline_node(self, state: AgentState) -> AgentState:
        """Step 5: Compare with baseline"""
        print(f"[Step 5] Comparing with baseline...")
        
        comparison = self.historian.compare_with_baseline(
            state['baseline_summary'],
            state['raw_description'],
            state['classification_label'],
            state['anomaly_list'] if state['anomalies_detected'] else None,
            datetime.now()
        )
        
        state['comparative_report'] = comparison['report']
        state['alert_level'] = comparison['alert_level']
        
        print(f"  → Alert level: {state['alert_level']}")
        
        return state
    
    def finalize_node(self, state: AgentState) -> AgentState:
        """Step 6: Finalize and determine if manual review needed"""
        print(f"[Step 6] Finalizing analysis...")
        
        # Determine if manual review is required
        requires_review = (
            state['used_clip_fallback'] or
            state['confidence_score'] < 0.7 or
            state['alert_level'] in ['high', 'medium'] or
            state['anomalies_detected']
        )
        
        state['requires_manual_review'] = requires_review
        
        if requires_review:
            state['status'] = "Manual Review Required"
            print(f"  → ⚠️  Manual review required")
        else:
            state['status'] = "Nominal"
            print(f"  → ✓ Status: Nominal")
        
        return state
    
    def save_to_db_node(self, state: AgentState) -> AgentState:
        """Step 7: Save to database"""
        print(f"[Step 7] Saving to database...")
        
        record = AnalysisRecord(
            location_id=state['location_id'],
            timestamp=datetime.now(),
            image_path=state['image_path'],
            raw_description=state['raw_description'],
            classification_label=state['classification_label'],
            meta_class=self.clusterer.get_meta_class_for_label(
                state['classification_label'], 
                state['meta_classes']
            ) if state['meta_classes'] else None,
            confidence_score=state['confidence_score'],
            detected_anomalies=state['anomaly_list'] if state['anomalies_detected'] else None,
            geo_context=state['geo_context'],
            temporal_context=state['temporal_context'],
            trend_summary=state['baseline_summary'],
            comparative_report=state['comparative_report'],
            used_clip_fallback=int(state['used_clip_fallback']),
            requires_manual_review=int(state['requires_manual_review']),
            alert_level=state['alert_level']
        )
        
        self.db.add(record)
        self.db.commit()
        
        print(f"  → ✓ Saved record ID: {record.id}")
        
        return state
    
    def run(self, 
            image_path: str,
            location_id: str,
            classes: List[str],
            geo_context: Optional[Dict] = None,
            temporal_context: Optional[str] = None) -> Dict:
        """
        Main entry point to run the agent
        """
        print(f"\n{'='*60}")
        print(f"SURVEILLANCE AGENT WORKFLOW")
        print(f"{'='*60}")
        print(f"Image: {image_path}")
        print(f"Location: {location_id}")
        print(f"Classes: {len(classes)} provided")
        print(f"{'='*60}\n")
        
        initial_state = AgentState(
            image_path=image_path,
            location_id=location_id,
            geo_context=geo_context,
            temporal_context=temporal_context,
            classes=classes,
            meta_classes=None,
            effective_classes=[],
            raw_description="",
            classification_label="",
            confidence_score=0.0,
            used_clip_fallback=False,
            anomalies_detected=False,
            anomaly_list=[],
            historical_records=[],
            baseline_summary="",
            comparative_report="",
            alert_level="nominal",
            requires_manual_review=False,
            status="",
            previous_image_path=None
        )
        
        # Run the workflow
        final_state = self.workflow.invoke(initial_state)
        
        print(f"\n{'='*60}")
        print(f"WORKFLOW COMPLETE")
        print(f"{'='*60}\n")
        
        # Return structured output for API
        return {
            "status": final_state['status'],
            "alert_level": final_state['alert_level'],
            "classification": {
                "label": final_state['classification_label'],
                "confidence": final_state['confidence_score'],
                "meta_class": self.clusterer.get_meta_class_for_label(
                    final_state['classification_label'],
                    final_state['meta_classes']
                ) if final_state['meta_classes'] else None
            },
            "description": final_state['raw_description'],
            "anomalies": {
                "detected": final_state['anomalies_detected'],
                "list": final_state['anomaly_list']
            },
            "analysis": {
                "baseline_summary": final_state['baseline_summary'],
                "comparative_report": final_state['comparative_report']
            },
            "visualization": {
                "current_image": final_state['image_path'],
                "previous_image": final_state['previous_image_path']
            },
            "flags": {
                "requires_manual_review": final_state['requires_manual_review'],
                "used_clip_fallback": final_state['used_clip_fallback'],
                "low_confidence": final_state['confidence_score'] < 0.7
            }
        }