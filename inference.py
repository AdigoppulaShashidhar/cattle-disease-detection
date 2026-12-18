"""
Inference Script for Cattle Disease Classification
Supports both CNN-only and CNN+SVM pipelines
"""

import torch
import cv2
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import json
import joblib
from pathlib import Path
import argparse

from config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, MODELS_DIR
from models import CNNBackbone
from cattle_validator import create_cattle_validator


class CattleDiseasePredictor:
    """Predictor for cattle disease classification"""
    
    def __init__(self, model_type='cnn', backbone='efficientnet_b0', device='cuda'):
        """
        Initialize predictor
        
        Args:
            model_type: 'cnn' or 'svm'
            backbone: CNN backbone name
            device: 'cuda' or 'cpu'
        """
        # Set random seeds for reproducibility - ensures same image always gives same prediction
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        np.random.seed(42)
        
        # Enable deterministic mode for consistent predictions
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        self.model_type = model_type
        self.backbone = backbone
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Load class mapping
        if model_type == 'cnn':
            model_path = MODELS_DIR / f"cnn_{backbone}_best.pth"
        else:
            model_path = MODELS_DIR / f"cnn_{backbone}_best.pth"
        
        checkpoint = torch.load(model_path, map_location=self.device)
        self.class_to_idx = checkpoint['class_to_idx']
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        self.num_classes = len(self.class_to_idx)
        
        # Load CNN model
        self.cnn_model = CNNBackbone(
            backbone_name=backbone,
            num_classes=self.num_classes,
            pretrained=False
        )
        self.cnn_model.load_state_dict(checkpoint['model_state_dict'])
        self.cnn_model.to(self.device)
        self.cnn_model.eval()
        
        # Explicitly disable dropout for deterministic inference
        for module in self.cnn_model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0
        
        # Load SVM if needed
        if model_type == 'svm':
            svm_path = MODELS_DIR / f"svm_{backbone}_model.pkl"
            scaler_path = MODELS_DIR / f"svm_{backbone}_scaler.pkl"
            
            self.svm_model = joblib.load(svm_path)
            self.scaler = joblib.load(scaler_path)
        else:
            self.svm_model = None
            self.scaler = None
        
        # Preprocessing transform - MUST be deterministic (no random augmentation)
        self.transform = A.Compose([
            A.Resize(IMAGE_SIZE, IMAGE_SIZE),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
        
        # Initialize cattle validator
        self.cattle_validator = create_cattle_validator(method='auto', confidence_threshold=0.3)
        
        print(f"Loaded {model_type.upper()} model with {backbone} backbone")
        print(f"Classes: {list(self.class_to_idx.keys())}")
        print("Deterministic mode enabled for consistent predictions")
        print("Cattle validation enabled")
    
    def preprocess_image(self, image_path):
        """Preprocess image for inference"""
        # Load image
        if isinstance(image_path, str) or isinstance(image_path, Path):
            image = cv2.imread(str(image_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image_path, np.ndarray):
            image = image_path
        else:
            raise ValueError("image_path must be a file path or numpy array")
        
        # Apply transforms
        augmented = self.transform(image=image)
        image_tensor = augmented['image'].unsqueeze(0)  # Add batch dimension
        
        return image_tensor
    
    def predict(self, image_path, return_probs=True, skip_validation=False):
        """
        Predict disease class for an image
        
        Args:
            image_path: Path to image or numpy array
            return_probs: Whether to return class probabilities
            skip_validation: Skip cattle validation (for testing purposes)
        
        Returns:
            prediction: Predicted class name
            confidence: Confidence score
            probabilities: Class probabilities (if return_probs=True)
        
        Raises:
            ValueError: If image does not contain cattle
        """
        # Validate that image contains cattle
        if not skip_validation:
            is_valid, validation_confidence, validation_message = self.cattle_validator.validate_image(image_path)
            if not is_valid:
                raise ValueError(f"Not a cattle image: {validation_message}")
        
        # Preprocess
        image_tensor = self.preprocess_image(image_path)
        image_tensor = image_tensor.to(self.device)
        
        with torch.no_grad():
            if self.model_type == 'cnn':
                # CNN prediction
                logits = self.cnn_model(image_tensor)
                probs = torch.softmax(logits, dim=1)
                confidence, pred_idx = torch.max(probs, dim=1)
                
                pred_idx = pred_idx.item()
                confidence = confidence.item()
                probs = probs.cpu().numpy()[0]
                
            else:
                # CNN + SVM prediction
                embedding = self.cnn_model.get_embedding(image_tensor)
                embedding = embedding.cpu().numpy()
                
                # Scale embedding
                embedding_scaled = self.scaler.transform(embedding)
                
                # SVM prediction
                pred_idx = self.svm_model.predict(embedding_scaled)[0]
                probs = self.svm_model.predict_proba(embedding_scaled)[0]
                confidence = probs[pred_idx]
        
        # Get class name
        prediction = self.idx_to_class[pred_idx]
        
        if return_probs:
            # Create probability dictionary
            prob_dict = {self.idx_to_class[i]: float(probs[i]) for i in range(len(probs))}
            return prediction, confidence, prob_dict
        else:
            return prediction, confidence
    
    def predict_batch(self, image_paths, return_probs=True):
        """Predict for a batch of images"""
        results = []
        
        for image_path in image_paths:
            try:
                if return_probs:
                    pred, conf, probs = self.predict(image_path, return_probs=True)
                    results.append({
                        'image': str(image_path),
                        'prediction': pred,
                        'confidence': float(conf),
                        'probabilities': probs
                    })
                else:
                    pred, conf = self.predict(image_path, return_probs=False)
                    results.append({
                        'image': str(image_path),
                        'prediction': pred,
                        'confidence': float(conf)
                    })
            except Exception as e:
                results.append({
                    'image': str(image_path),
                    'error': str(e)
                })
        
        return results


def main():
    """Command-line interface for inference"""
    parser = argparse.ArgumentParser(description='Cattle Disease Classification Inference')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--model_type', type=str, default='cnn', choices=['cnn', 'svm'],
                       help='Model type: cnn or svm')
    parser.add_argument('--backbone', type=str, default='efficientnet_b0',
                       help='CNN backbone name')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'],
                       help='Device to use')
    parser.add_argument('--output', type=str, default=None,
                       help='Output JSON file path')
    
    args = parser.parse_args()
    
    # Create predictor
    predictor = CattleDiseasePredictor(
        model_type=args.model_type,
        backbone=args.backbone,
        device=args.device
    )
    
    # Predict
    prediction, confidence, probabilities = predictor.predict(args.image, return_probs=True)
    
    # Print results
    print("\n" + "="*80)
    print("PREDICTION RESULTS")
    print("="*80)
    print(f"Image: {args.image}")
    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence:.4f}")
    print("\nClass Probabilities:")
    for cls, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
        print(f"  {cls}: {prob:.4f}")
    print("="*80)
    
    # Save to JSON if requested
    if args.output:
        result = {
            'image': args.image,
            'prediction': prediction,
            'confidence': float(confidence),
            'probabilities': probabilities
        }
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved results to: {args.output}")


if __name__ == "__main__":
    main()
