# gvl_core.py
"""
Core GVL pipeline implementing the full zero-shot classification approach
from the GeoVision Labeler paper
"""
from typing import Dict, List, Optional, Tuple
import os
import re
import torch
from PIL import Image
from transformers import (
    AutoProcessor, 
    AutoModelForVision2Seq,
    AutoModelForCausalLM,
    AutoTokenizer,
    CLIPProcessor,
    CLIPModel,
    pipeline
)

class GVLPipeline:
    def __init__(self, mock_mode: bool = False, 
                 vision_model: str = "microsoft/kosmos-2-patch14-224",
                 classifier_model: str = "meta-llama/Llama-3.1-8B-Instruct",
                 clip_model: str = "openai/clip-vit-large-patch14",
                 device: str = None):
        """
        Initialize GVL pipeline with vision and language models
        
        Args:
            mock_mode: If True, use mock implementations for testing
            vision_model: HuggingFace model ID for vLLM (Stage 1)
            classifier_model: HuggingFace model ID for LLM classifier (Stage 2)
            clip_model: CLIP model for fallback classification
            device: Device to run models on
        """
        self.mock_mode = mock_mode
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        if not mock_mode:
            print(f"Initializing GVL Pipeline on {self.device}...")
            
            # Stage 1: Vision LLM for description generation
            print(f"  Loading vision model: {vision_model}")
            self.vision_processor = AutoProcessor.from_pretrained(vision_model)
            self.vision_model = AutoModelForVision2Seq.from_pretrained(vision_model).to(self.device)
            
            # Stage 2: LLM for classification
            print(f"  Loading classifier model: {classifier_model}")
            self.classifier_tokenizer = AutoTokenizer.from_pretrained(classifier_model)
            self.classifier_model = AutoModelForCausalLM.from_pretrained(classifier_model).to(self.device)
            self.classifier_pipeline = pipeline(
                "text-generation",
                model=self.classifier_model,
                tokenizer=self.classifier_tokenizer,
                device=self.device
            )
            
            # Fallback: CLIP for direct image classification
            print(f"  Loading CLIP fallback: {clip_model}")
            self.clip_processor = CLIPProcessor.from_pretrained(clip_model)
            self.clip_model = CLIPModel.from_pretrained(clip_model).to(self.device)
            
            print("  GVL Pipeline initialized successfully!")
    
    def describe_image(
        self, 
        image_path: str, 
        geo_context: Optional[Dict] = None,
        temporal_context: Optional[str] = None,
        classes: Optional[List[str]] = None,
        include_classes: bool = True,
        include_filename: bool = True,
        apply_template: bool = False
    ) -> str:
        """
        Stage 1: Generate vLLM description with context injection
        
        Args:
            image_path: Path to the image file
            geo_context: Geographic metadata (lat, lon, zone, etc.)
            temporal_context: Temporal information (date/time)
            classes: List of possible classes (optional, used if <= 10)
            include_classes: Whether to include classes in prompt
            include_filename: Whether to include filename in prompt
            apply_template: Use role/content template for vision model
            
        Returns:
            Detailed textual description of the image
        """
        if self.mock_mode:
            return self._mock_describe_image(image_path, geo_context, temporal_context)
        
        # Load and preprocess image
        image = Image.open(image_path).convert("RGB")
        filename = os.path.basename(image_path).split(".")[0]
        
        # Build enriched prompt
        prompt = self._build_vlm_prompt(
            geo_context=geo_context,
            temporal_context=temporal_context,
            classes=classes if (include_classes and classes and len(classes) <= 10) else None,
            filename=filename if include_filename else None
        )
        
        # Generate description using vLLM
        if apply_template:
            # Use structured template (for models that support it)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
            input_text = self.vision_processor.apply_chat_template(
                messages, add_generation_prompt=True
            )
            inputs = self.vision_processor(
                image, input_text, 
                add_special_tokens=False, 
                return_tensors="pt"
            ).to(self.device)
        else:
            # Standard prompt
            inputs = self.vision_processor(
                text=[prompt], 
                images=[image], 
                return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate with reasonable length
        max_new_tokens = 128
        generated_ids = self.vision_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            use_cache=True
        )
        
        # Decode and clean description
        generated_text = self.vision_processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]
        
        # Clean up the output
        description = self._clean_description(generated_text, prompt)
        
        return description
    
    def classify_description(
        self, 
        description: str, 
        classes: List[str],
        meta_classes: Optional[Dict] = None,
        image_path: Optional[str] = None
    ) -> Tuple[str, float, bool]:
        """
        Stage 2: Classify description into label using LLM
        Implements hierarchical classification when meta_classes is provided
        
        Args:
            description: Text description from Stage 1
            classes: List of target classes (top-level or flat)
            meta_classes: Optional meta-class mapping for hierarchical classification
            image_path: Path to image (used for CLIP fallback)
            
        Returns:
            Tuple of (final_label, confidence, used_clip_fallback)
        """
        if self.mock_mode:
            return self._mock_classify(description, classes)
        
        # Hierarchical classification: iterate through depths
        if meta_classes is not None:
            return self._hierarchical_classify(description, classes, meta_classes, image_path)
        else:
            # Flat classification: single step
            return self._single_classify(description, classes, image_path)
    
    def _hierarchical_classify(
        self,
        description: str,
        top_level_classes: List[str],
        meta_classes: Dict,
        image_path: Optional[str]
    ) -> Tuple[str, float, bool]:
        """
        Perform hierarchical classification by iterating through depth levels
        
        Args:
            description: Text description from Stage 1
            top_level_classes: List of top-level meta-class names
            meta_classes: Hierarchical mapping of meta-classes to sub-classes
            image_path: Path to image (for CLIP fallback)
            
        Returns:
            Tuple of (final_label, confidence, used_clip_fallback)
        """
        label_tree = []
        current_candidates = top_level_classes
        temp_hierarchy = meta_classes.copy()
        used_clip = False
        
        # Get hierarchy depth
        depth = self._get_hierarchy_depth(meta_classes)
        
        # Iterate through each level of the hierarchy
        for level in range(depth + 1):
            # Classify at current level
            label, confidence, clip_used = self._single_classify(
                description, 
                current_candidates, 
                image_path
            )
            
            # Track if we used CLIP at any level
            if clip_used:
                used_clip = True
            
            # Apply fallback if label not in current candidates
            label = self._fallback_label(
                label, 
                current_candidates, 
                image_path, 
                description
            )
            
            label_tree.append(label)
            
            # Navigate to next level if possible
            if temp_hierarchy is not None and isinstance(temp_hierarchy, dict) and label in temp_hierarchy:
                next_level = temp_hierarchy[label]
                
                # Extract candidate classes for next level
                if isinstance(next_level, dict):
                    current_candidates = list(next_level.keys())
                    temp_hierarchy = next_level
                elif isinstance(next_level, list):
                    current_candidates = next_level
                    temp_hierarchy = None  # Reached leaf level
                else:
                    # Can't go deeper
                    break
            else:
                # No more levels to traverse
                break
        
        # Return the finest-grained label (last in tree)
        final_label = label_tree[-1] if label_tree else current_candidates[0]
        
        # Average confidence across levels (or use last level's confidence)
        final_confidence = confidence
        
        return final_label, final_confidence, used_clip
    
    def _single_classify(
        self,
        description: str,
        classes: List[str],
        image_path: Optional[str]
    ) -> Tuple[str, float, bool]:
        """
        Perform a single classification step at one hierarchy level
        
        Args:
            description: Text description
            classes: List of candidate classes at this level
            image_path: Path to image (for CLIP fallback)
            
        Returns:
            Tuple of (label, confidence, used_clip_fallback)
        """
        # Build classification prompt
        prompt = self._build_classification_prompt(description, classes)
        
        # Run LLM classifier
        messages = [
            {"role": "system", "content": "You are a classifier."},
            {"role": "user", "content": prompt}
        ]
        
        response = self.classifier_pipeline(
            messages,
            max_new_tokens=28,
            do_sample=False,
            temperature=None,
            top_p=1.0,
            return_full_text=False,
            pad_token_id=self.classifier_tokenizer.eos_token_id,
            eos_token_id=self.classifier_tokenizer.eos_token_id
        )
        
        # Extract classification
        classification = response[0]["generated_text"].strip()
        
        # Clean up classification
        if classification and classification[-1] in [".", ",", "!", "?"]:
            classification = classification[:-1]
        classification = classification.strip()
        
        # Validate classification
        if classification in classes:
            # Valid classification - estimate confidence
            confidence = 0.85  # Default high confidence for valid LLM output
            return classification, confidence, False
        else:
            # Invalid classification - fallback to CLIP
            if image_path and os.path.exists(image_path):
                print(f"  ⚠️  LLM returned invalid label '{classification}', using CLIP fallback")
                return self._clip_fallback(image_path, classes, description)
            else:
                # No image available, try to match closest class
                matched_class = self._fuzzy_match_class(classification, classes)
                if matched_class:
                    print(f"  ⚠️  Fuzzy matched '{classification}' to '{matched_class}'")
                    return matched_class, 0.65, False
                else:
                    # Return first class as last resort
                    print(f"  ⚠️  Could not match '{classification}', defaulting to first class")
                    return classes[0], 0.50, True
    
    def _build_vlm_prompt(
        self,
        geo_context: Optional[Dict],
        temporal_context: Optional[str],
        classes: Optional[List[str]],
        filename: Optional[str]
    ) -> str:
        """Build enriched prompt for vLLM (Stage 1)"""
        prompt = "This is a satellite image. "
        
        if geo_context:
            if 'zone' in geo_context:
                prompt += f"The image is from location {geo_context['zone']} "
            if 'lat' in geo_context and 'lon' in geo_context:
                prompt += f"at coordinates ({geo_context['lat']}, {geo_context['lon']}). "
        
        if filename:
            prompt += f"The file name with geo-information is {filename}. "
        
        if temporal_context:
            prompt += f"Image captured on {temporal_context}. "
        
        if classes and len(classes) <= 10:
            prompt += f"The image may belong to one of these classes: {', '.join(classes)}. "
        
        prompt += "Provide a detailed description of the image: "
        
        return prompt
    
    def _build_classification_prompt(self, description: str, classes: List[str]) -> str:
        """Build prompt for LLM classification (Stage 2)"""
        prompt = (
            f"Given a text describing a place, output one of the following classes: {', '.join(classes)}. "
            f"Don't output anything else but one of the classes. "
            f"Description: {description}. "
            f"Class: "
        )
        return prompt
    
    def _clean_description(self, generated_text: str, prompt: str) -> str:
        """Clean generated description by removing tags and prompt echoes"""
        # Remove any XML-like tags
        generated_text = re.sub(r"<.*?>.*?<.*?>", "", generated_text)
        
        # Remove role markers
        generated_text = generated_text.replace("user\n\n", "").replace("assistant\n\n", "")
        
        # Try to remove the prompt from the description
        prompt_lower = prompt.lower()
        desc_lower = generated_text.lower()
        
        # Find where the actual description starts
        description = re.sub(
            rf"^.*?{re.escape(prompt_lower)}", 
            "", 
            desc_lower
        ).strip()
        
        # If nothing left, use original
        if not description:
            description = generated_text.strip()
        
        return description
    
    def _clip_fallback(
        self, 
        image_path: str, 
        classes: List[str],
        context: str = "This is a satellite image. "
    ) -> Tuple[str, float, bool]:
        """
        Use CLIP for direct image classification when LLM fails
        
        Args:
            image_path: Path to image
            classes: List of target classes
            context: Context string to prepend to class labels
            
        Returns:
            Tuple of (label, confidence, True)
        """
        image = Image.open(image_path).convert("RGB")
        
        # Build class prompts with context
        text_inputs = [f"{context.strip()} Label '{label}'.".strip() for label in classes]
        
        # Prepare inputs
        inputs = self.clip_processor(
            text=text_inputs,
            images=image,
            return_tensors="pt",
            padding=True
        ).to(self.device)
        
        # Get predictions
        outputs = self.clip_model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1).squeeze()
        
        pred_idx = torch.argmax(probs).item()
        confidence = probs[pred_idx].item()
        
        return classes[pred_idx], confidence, True
    
    def _fuzzy_match_class(self, predicted: str, classes: List[str]) -> Optional[str]:
        """Try to fuzzy match a predicted label to valid classes"""
        predicted_lower = predicted.lower()
        
        # Try exact substring match
        for cls in classes:
            if cls.lower() in predicted_lower or predicted_lower in cls.lower():
                return cls
        
        return None
    
    def _fallback_label(
        self,
        label: str,
        classes: List[str],
        image_path: Optional[str],
        description: str
    ) -> str:
        """
        Fallback mechanism to handle cases where label is not in current hierarchy level
        Implements the logic from main.py's fallback_label function
        
        Args:
            label: Predicted label
            classes: Valid classes at current level
            image_path: Path to image
            description: Image description
            
        Returns:
            Valid label from classes list
        """
        if label in classes:
            return label
        
        # Log warning and try to find closest match
        print(f"  ⚠️  Label '{label}' not found in classes. Trying closest match...")
        
        # Try fuzzy matching
        matched_classes = sorted(
            [
                (class_name, label.find(class_name))
                for class_name in classes
                if class_name in label and label.find(class_name) >= 0
            ]
            + [
                (class_name, class_name.find(label))
                for class_name in classes
                if label in class_name and class_name.find(label) >= 0
            ],
            key=lambda x: x[1]
        )
        
        if matched_classes:
            # Use the closest match
            matched_label = matched_classes[0][0]
            print(f"  ✓ Matched '{label}' to '{matched_label}'")
            return matched_label
        else:
            # Fall back to CLIP classification
            if image_path and os.path.exists(image_path):
                print(f"  ⚠️  No closest match for '{label}'. Falling back to CLIP.")
                clip_label, _, _ = self._clip_fallback(image_path, classes, description)
                return clip_label
            else:
                # Last resort: return first class
                print(f"  ⚠️  No match found, defaulting to first class: {classes[0]}")
                return classes[0]
    
    def _get_hierarchy_depth(self, hierarchy: Dict) -> int:
        """
        Calculate the depth of a hierarchical dictionary
        Implements the logic from main.py's get_hierarchy_depth function
        
        Args:
            hierarchy: Nested dictionary structure
            
        Returns:
            Maximum depth of the hierarchy
        """
        depth = 0
        if isinstance(hierarchy, dict):
            for v in hierarchy.values():
                depth = max(depth, 1 + self._get_hierarchy_depth(v))
        return depth
    
    # Mock implementations for testing
    def _mock_describe_image(
        self, 
        image_path: str, 
        geo_context: Optional[Dict],
        temporal_context: Optional[str]
    ) -> str:
        """Mock description for testing"""
        base_desc = f"Mock description for {os.path.basename(image_path)}: "
        base_desc += "A satellite image showing urban development with buildings and infrastructure. "
        
        if geo_context:
            base_desc += f"Located at coordinates {geo_context.get('lat', 'N/A')}, {geo_context.get('lon', 'N/A')}. "
        
        if temporal_context:
            base_desc += f"Image captured on {temporal_context}. "
        
        base_desc += "Visible features include roads, structures, and vegetation."
        return base_desc
    
    def _mock_classify(
        self, 
        description: str, 
        classes: List[str]
    ) -> Tuple[str, float, bool]:
        """Mock classification for testing"""
        desc_lower = description.lower()
        
        # Simple keyword matching
        for cls in classes:
            if cls.lower() in desc_lower:
                return cls, 0.85, False
        
        # Return first class as fallback
        return classes[0], 0.65, True