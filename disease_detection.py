"""
Disease Detection Module for Veterinary Decision Support System
Integrates cattle validation, disease classification, and decision support
"""

import torch
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional
import json

from inference import CattleDiseasePredictor
from decision_engine import VeterinaryDecisionEngine


class VeterinaryDSS:
    """
    Complete Veterinary Decision Support System
    
    Pipeline:
    1. Validate image contains cattle
    2. Detect disease using pretrained model
    3. Generate comprehensive decision support report
    
    Ethical Constraints:
    - Does NOT prescribe medications
    - Does NOT provide dosages
    - Always recommends veterinary consultation
    - Provides general care guidance only
    """
    
    def __init__(
        self,
        model_type: str = 'cnn',
        backbone: str = 'efficientnet_b0',
        device: str = 'cpu',
        knowledge_base_path: str = 'knowledge_base.json'
    ):
        """
        Initialize the Veterinary Decision Support System
        
        Args:
            model_type: 'cnn' or 'svm'
            backbone: CNN backbone name
            device: 'cuda' or 'cpu'
            knowledge_base_path: Path to knowledge base JSON
        """
        print("=" * 80)
        print("Initializing Veterinary Decision Support System (DSS)")
        print("=" * 80)
        
        # Initialize disease predictor (includes cattle validation)
        print("\n[1/2] Loading disease detection model...")
        self.predictor = CattleDiseasePredictor(
            model_type=model_type,
            backbone=backbone,
            device=device
        )
        print("✓ Disease detection model loaded")
        
        # Initialize decision engine
        print("\n[2/2] Loading decision support engine...")
        self.decision_engine = VeterinaryDecisionEngine(
            knowledge_base_path=knowledge_base_path
        )
        print("✓ Decision support engine loaded")
        
        print("\n" + "=" * 80)
        print("Veterinary DSS Ready")
        print("=" * 80)
        print("\nETHICAL GUIDELINES:")
        for key, value in self.decision_engine.knowledge_base['ethical_guidelines'].items():
            print(f"  • {value}")
        print("=" * 80)
    
    def analyze_image(
        self,
        image_path: str,
        return_full_report: bool = True,
        save_report: bool = False,
        output_dir: str = "reports",
        skip_validation: bool = False
    ) -> Dict:
        """
        Complete analysis pipeline for cattle disease detection
        
        Args:
            image_path: Path to cattle image
            return_full_report: Whether to return full decision support report
            save_report: Whether to save report to file
            output_dir: Directory to save reports
            skip_validation: Force analysis even if cattle detection fails
            
        Returns:
            Dictionary containing analysis results and decision support report
            
        Raises:
            ValueError: If image does not contain cattle
        """
        print(f"\nAnalyzing image: {image_path}")
        print("-" * 80)
        
        # Step 1: Validate cattle and detect disease
        # The predictor already includes cattle validation
        try:
            print("[Step 1/2] Validating cattle and detecting disease...")
            prediction, confidence, probabilities = self.predictor.predict(
                image_path,
                return_probs=True,
                skip_validation=skip_validation  # Use validation flag
            )
            print(f"✓ Detection complete: {prediction} ({confidence*100:.2f}% confidence)")
            
        except ValueError as e:
            # Cattle validation failed
            print(f"✗ Validation failed: {str(e)}")
            return {
                "success": False,
                "error": "cattle_validation_failed",
                "message": str(e),
                "recommendation": "Please upload a valid cattle image."
            }
        
        # Step 2: Generate decision support report
        if return_full_report:
            print("[Step 2/2] Generating decision support report...")
            report = self.decision_engine.generate_decision_report(
                disease=prediction,
                confidence=confidence,
                image_path=image_path,
                probabilities=probabilities
            )
            print("✓ Decision support report generated")
        else:
            report = None
        
        # Save report if requested
        if save_report and report:
            output_path = Path(output_dir)
            output_path.mkdir(exist_ok=True)
            
            # Generate filename with timestamp
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"veterinary_report_{timestamp}.json"
            filepath = output_path / filename
            
            self.decision_engine.save_report(report, str(filepath))
            print(f"✓ Report saved to: {filepath}")
        
        # Compile results
        result = {
            "success": True,
            "detection": {
                "disease": prediction,
                "confidence": float(confidence),
                "confidence_percentage": f"{confidence * 100:.2f}%"
            },
            "probabilities": {k: float(v) for k, v in probabilities.items()},
            "decision_support_report": report if return_full_report else None
        }
        
        print("-" * 80)
        print("✓ Analysis complete\n")
        
        return result
    
    def batch_analyze(
        self,
        image_paths: list,
        save_reports: bool = True,
        output_dir: str = "reports"
    ) -> list:
        """
        Analyze multiple images in batch
        
        Args:
            image_paths: List of image paths
            save_reports: Whether to save individual reports
            output_dir: Directory to save reports
            
        Returns:
            List of analysis results
        """
        results = []
        
        print(f"\nBatch Analysis: {len(image_paths)} images")
        print("=" * 80)
        
        for i, image_path in enumerate(image_paths, 1):
            print(f"\n[{i}/{len(image_paths)}] Processing: {image_path}")
            
            try:
                result = self.analyze_image(
                    image_path=image_path,
                    return_full_report=True,
                    save_report=save_reports,
                    output_dir=output_dir
                )
                results.append(result)
                
            except Exception as e:
                print(f"✗ Error processing {image_path}: {str(e)}")
                results.append({
                    "success": False,
                    "image_path": image_path,
                    "error": str(e)
                })
        
        print("\n" + "=" * 80)
        print(f"Batch Analysis Complete: {len(results)} images processed")
        print("=" * 80)
        
        return results
    
    def print_summary(self, result: Dict):
        """
        Print human-readable summary of analysis result
        
        Args:
            result: Analysis result dictionary
        """
        if not result['success']:
            print("\n" + "=" * 80)
            print("ANALYSIS FAILED")
            print("=" * 80)
            print(f"Error: {result.get('message', 'Unknown error')}")
            print(f"Recommendation: {result.get('recommendation', 'Please try again')}")
            print("=" * 80)
            return
        
        if result['decision_support_report']:
            summary = self.decision_engine.generate_text_summary(
                result['decision_support_report']
            )
            print("\n" + summary)
        else:
            print("\n" + "=" * 80)
            print("DETECTION RESULTS")
            print("=" * 80)
            print(f"Disease: {result['detection']['disease']}")
            print(f"Confidence: {result['detection']['confidence_percentage']}")
            print("=" * 80)


# Example usage and testing
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Veterinary Decision Support System - Disease Detection and Analysis'
    )
    parser.add_argument(
        '--image',
        type=str,
        required=True,
        help='Path to cattle image'
    )
    parser.add_argument(
        '--model_type',
        type=str,
        default='cnn',
        choices=['cnn', 'svm'],
        help='Model type to use'
    )
    parser.add_argument(
        '--backbone',
        type=str,
        default='efficientnet_b0',
        help='CNN backbone name'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cuda', 'cpu'],
        help='Device to use'
    )
    parser.add_argument(
        '--save_report',
        action='store_true',
        help='Save decision support report to file'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='reports',
        help='Directory to save reports'
    )
    
    args = parser.parse_args()
    
    # Initialize DSS
    dss = VeterinaryDSS(
        model_type=args.model_type,
        backbone=args.backbone,
        device=args.device
    )
    
    # Analyze image
    result = dss.analyze_image(
        image_path=args.image,
        return_full_report=True,
        save_report=args.save_report,
        output_dir=args.output_dir
    )
    
    # Print summary
    dss.print_summary(result)
