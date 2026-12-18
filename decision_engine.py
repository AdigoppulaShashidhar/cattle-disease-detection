"""
Decision Engine for Veterinary Decision Support System
Generates structured decision-support reports based on disease detection
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime


class VeterinaryDecisionEngine:
    """
    Decision Support Engine that generates comprehensive veterinary guidance
    based on disease detection results and confidence scores.
    
    ETHICAL CONSTRAINTS:
    - Does NOT prescribe medications or dosages
    - Does NOT claim to replace veterinarians
    - Always includes disclaimer for veterinary consultation
    - Provides general care guidance only
    """
    
    def __init__(self, knowledge_base_path: str = "knowledge_base.json"):
        """
        Initialize the decision engine
        
        Args:
            knowledge_base_path: Path to the knowledge base JSON file
        """
        self.knowledge_base_path = Path(knowledge_base_path)
        self.knowledge_base = self._load_knowledge_base()
        
    def _load_knowledge_base(self) -> Dict:
        """Load the knowledge base from JSON file"""
        try:
            with open(self.knowledge_base_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Knowledge base not found at {self.knowledge_base_path}. "
                "Please ensure knowledge_base.json exists."
            )
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in knowledge base: {e}")
    
    def _determine_risk_level(self, disease: str, confidence: float) -> Tuple[str, Dict]:
        """
        Determine risk level based on disease and confidence score
        
        Args:
            disease: Detected disease name
            confidence: Confidence score (0-1)
            
        Returns:
            Tuple of (risk_level, risk_info)
        """
        if disease not in self.knowledge_base['diseases']:
            return "unknown", {
                "severity": "Unknown",
                "urgency": "Veterinary consultation required for proper assessment"
            }
        
        risk_levels = self.knowledge_base['diseases'][disease]['risk_levels']
        
        # Determine risk level based on confidence thresholds
        if confidence >= risk_levels['high']['confidence_threshold']:
            return "high", risk_levels['high']
        elif confidence >= risk_levels['medium']['confidence_threshold']:
            return "medium", risk_levels['medium']
        else:
            return "low", risk_levels['low']
    
    def _interpret_confidence(self, confidence: float) -> Dict:
        """
        Interpret confidence score
        
        Args:
            confidence: Confidence score (0-1)
            
        Returns:
            Dictionary with confidence interpretation
        """
        interpretations = self.knowledge_base['confidence_interpretation']
        
        for level, info in interpretations.items():
            min_conf, max_conf = info['range']
            if min_conf <= confidence < max_conf:
                return {
                    "level": level,
                    "interpretation": info['interpretation'],
                    "score": confidence
                }
        
        # Default for edge case
        return {
            "level": "very_low",
            "interpretation": interpretations['very_low']['interpretation'],
            "score": confidence
        }
    
    def generate_decision_report(
        self,
        disease: str,
        confidence: float,
        image_path: Optional[str] = None,
        probabilities: Optional[Dict[str, float]] = None
    ) -> Dict:
        """
        Generate comprehensive decision support report
        
        Args:
            disease: Detected disease name
            confidence: Confidence score (0-1)
            image_path: Path to the analyzed image (optional)
            probabilities: Dictionary of all class probabilities (optional)
            
        Returns:
            Comprehensive decision support report dictionary
        """
        # Get disease information
        if disease in self.knowledge_base['diseases']:
            disease_info = self.knowledge_base['diseases'][disease]
        else:
            disease_info = {
                "description": "Unknown condition",
                "general_care": ["Consult a veterinarian immediately"],
                "prevention": [],
                "warning_signs": []
            }
        
        # Determine risk level
        risk_level, risk_info = self._determine_risk_level(disease, confidence)
        
        # Interpret confidence
        confidence_info = self._interpret_confidence(confidence)
        
        # Build the report
        report = {
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "system_version": "1.0.0",
                "image_path": image_path
            },
            "detection": {
                "disease": disease,
                "description": disease_info.get("description", ""),
                "confidence": {
                    "score": round(confidence, 4),
                    "percentage": f"{confidence * 100:.2f}%",
                    "level": confidence_info['level'],
                    "interpretation": confidence_info['interpretation']
                }
            },
            "risk_assessment": {
                "level": risk_level.upper(),
                "severity": risk_info['severity'],
                "urgency": risk_info['urgency']
            },
            "general_care_guidance": {
                "immediate_actions": disease_info.get("general_care", []),
                "prevention_measures": disease_info.get("prevention", []),
                "warning_signs_to_monitor": disease_info.get("warning_signs", [])
            },
            "alternative_possibilities": self._format_alternatives(probabilities) if probabilities else None,
            "disclaimer": self.knowledge_base['general_disclaimer'],
            "ethical_guidelines": self.knowledge_base['ethical_guidelines']
        }
        
        return report
    
    def _format_alternatives(self, probabilities: Dict[str, float], top_n: int = 3) -> List[Dict]:
        """
        Format alternative disease possibilities
        
        Args:
            probabilities: Dictionary of disease probabilities
            top_n: Number of top alternatives to include
            
        Returns:
            List of alternative possibilities
        """
        # Sort by probability
        sorted_probs = sorted(
            probabilities.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        alternatives = []
        for disease, prob in sorted_probs[:top_n]:
            alternatives.append({
                "disease": disease,
                "probability": round(prob, 4),
                "percentage": f"{prob * 100:.2f}%"
            })
        
        return alternatives
    
    def generate_text_summary(self, report: Dict) -> str:
        """
        Generate human-readable text summary from report
        
        Args:
            report: Decision support report dictionary
            
        Returns:
            Formatted text summary
        """
        summary = []
        summary.append("=" * 80)
        summary.append("VETERINARY DECISION SUPPORT REPORT")
        summary.append("=" * 80)
        summary.append("")
        
        # Detection
        summary.append("DETECTION RESULTS:")
        summary.append(f"  Disease: {report['detection']['disease']}")
        summary.append(f"  Description: {report['detection']['description']}")
        summary.append(f"  Confidence: {report['detection']['confidence']['percentage']} ({report['detection']['confidence']['level'].upper()})")
        summary.append(f"  Interpretation: {report['detection']['confidence']['interpretation']}")
        summary.append("")
        
        # Risk Assessment
        summary.append("RISK ASSESSMENT:")
        summary.append(f"  Risk Level: {report['risk_assessment']['level']}")
        summary.append(f"  Severity: {report['risk_assessment']['severity']}")
        summary.append(f"  Urgency: {report['risk_assessment']['urgency']}")
        summary.append("")
        
        # General Care
        summary.append("GENERAL CARE GUIDANCE:")
        summary.append("  Immediate Actions:")
        for action in report['general_care_guidance']['immediate_actions']:
            summary.append(f"    • {action}")
        summary.append("")
        
        # Warning Signs
        if report['general_care_guidance']['warning_signs_to_monitor']:
            summary.append("  Warning Signs to Monitor:")
            for sign in report['general_care_guidance']['warning_signs_to_monitor']:
                summary.append(f"    • {sign}")
            summary.append("")
        
        # Prevention
        if report['general_care_guidance']['prevention_measures']:
            summary.append("  Prevention Measures:")
            for measure in report['general_care_guidance']['prevention_measures']:
                summary.append(f"    • {measure}")
            summary.append("")
        
        # Alternatives
        if report['alternative_possibilities']:
            summary.append("ALTERNATIVE POSSIBILITIES:")
            for alt in report['alternative_possibilities']:
                summary.append(f"  • {alt['disease']}: {alt['percentage']}")
            summary.append("")
        
        # Disclaimer
        summary.append("=" * 80)
        summary.append("IMPORTANT DISCLAIMER:")
        summary.append(report['disclaimer'])
        summary.append("=" * 80)
        
        return "\n".join(summary)
    
    def save_report(self, report: Dict, output_path: str):
        """
        Save report to JSON file
        
        Args:
            report: Decision support report
            output_path: Path to save the report
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)


# Example usage
if __name__ == "__main__":
    # Initialize decision engine
    engine = VeterinaryDecisionEngine()
    
    # Example: Generate report for Lumpy Skin Disease detection
    report = engine.generate_decision_report(
        disease="Lumpy Skin Disease",
        confidence=0.87,
        image_path="example_cattle.jpg",
        probabilities={
            "Lumpy Skin Disease": 0.87,
            "Healthy": 0.10,
            "Foot and Mouth Disease": 0.03
        }
    )
    
    # Print text summary
    print(engine.generate_text_summary(report))
    
    # Save to file
    engine.save_report(report, "decision_report.json")
    print("\nReport saved to decision_report.json")
