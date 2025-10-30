# semantic_clustering.py
"""
Dynamic semantic clustering using LangChain and LLMs
"""
from typing import List, Dict, Optional
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
import hashlib
import json

class MetaClassStructure(BaseModel):
    """Structure for meta-classes"""
    meta_classes: Dict[str, List[str]] = Field(description="Dictionary mapping meta-class names to lists of original classes")

class SemanticClusterer:
    def __init__(self, mock_mode: bool = False, model_name: str = "gpt-4o-mini"):
        self.mock_mode = mock_mode
        if not mock_mode:
            self.llm = ChatOpenAI(model=model_name, temperature=0)
        
        self.clustering_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert at semantic clustering and taxonomy organization."),
            ("user", """Given the following list of {num_classes} classes, organize them into {num_clusters} semantically coherent meta-classes.

Classes: {classes}

Requirements:
1. Each meta-class should have a clear, descriptive name
2. Group similar/related concepts together
3. Ensure all classes are assigned to exactly one meta-class
4. Output ONLY a JSON object with this structure:
{{"meta_classes": {{"MetaClass1": ["class1", "class2"], "MetaClass2": ["class3", "class4"]}}}}

Your response:""")
        ])
        
        self.parser = JsonOutputParser(pydantic_object=MetaClassStructure)
    
    def should_cluster(self, classes: List[str], threshold: int = 10) -> bool:
        """Determine if clustering is needed based on class count"""
        return len(classes) > threshold
    
    def compute_hash(self, classes: List[str]) -> str:
        """Compute hash for class list to enable caching"""
        class_str = ",".join(sorted(classes))
        return hashlib.sha256(class_str.encode()).hexdigest()
    
    def cluster_classes(
        self, 
        classes: List[str], 
        num_clusters: Optional[int] = None
    ) -> Dict[str, List[str]]:
        """
        Perform semantic clustering of classes into meta-classes
        """
        if self.mock_mode:
            return self._mock_cluster(classes, num_clusters)
        
        if num_clusters is None:
            # Heuristic: aim for sqrt(n) clusters
            num_clusters = max(3, int(len(classes) ** 0.5))
        
        prompt = self.clustering_prompt.format_messages(
            num_classes=len(classes),
            num_clusters=num_clusters,
            classes=", ".join(classes)
        )
        
        try:
            response = self.llm.invoke(prompt)
            result = self.parser.parse(response.content)
            return result["meta_classes"]
        except Exception as e:
            print(f"Clustering error: {e}")
            # Fallback: simple alphabetical grouping
            return self._fallback_cluster(classes, num_clusters)
    
    def _mock_cluster(self, classes: List[str], num_clusters: Optional[int]) -> Dict[str, List[str]]:
        """Mock clustering for testing"""
        if num_clusters is None:
            num_clusters = max(3, int(len(classes) ** 0.5))
        
        # Simple grouping by first letter for testing
        meta_classes = {}
        classes_per_cluster = max(1, len(classes) // num_clusters)
        
        for i in range(num_clusters):
            start = i * classes_per_cluster
            end = start + classes_per_cluster if i < num_clusters - 1 else len(classes)
            cluster_classes = classes[start:end]
            
            if cluster_classes:
                meta_name = f"Category_{chr(65+i)}"  # A, B, C, etc.
                meta_classes[meta_name] = cluster_classes
        
        return meta_classes
    
    def _fallback_cluster(self, classes: List[str], num_clusters: int) -> Dict[str, List[str]]:
        """Fallback clustering strategy"""
        meta_classes = {}
        classes_per_cluster = max(1, len(classes) // num_clusters)
        
        for i in range(num_clusters):
            start = i * classes_per_cluster
            end = start + classes_per_cluster if i < num_clusters - 1 else len(classes)
            cluster_classes = classes[start:end]
            
            if cluster_classes:
                meta_name = f"Group_{i+1}"
                meta_classes[meta_name] = cluster_classes
        
        return meta_classes
    
    def get_meta_class_for_label(
        self, 
        label: str, 
        meta_class_structure: Dict[str, List[str]]
    ) -> Optional[str]:
        """Find which meta-class a label belongs to"""
        for meta_name, classes in meta_class_structure.items():
            if label in classes:
                return meta_name
        return None