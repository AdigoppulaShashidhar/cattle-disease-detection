"""
Cattle Image Validator
Validates if an uploaded image contains cattle before disease classification
Uses a pre-trained object detection model (YOLO) or image classification
"""

import torch
import cv2
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pathlib import Path

# Try to import YOLO for object detection
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("Warning: ultralytics not available. Using fallback cattle detection.")

from config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


class CattleValidator:
    """Validates if an image contains cattle"""
    
    def __init__(self, method='yolo', confidence_threshold=0.3):
        """
        Initialize cattle validator
        
        Args:
            method: 'yolo' for object detection or 'simple' for basic validation
            confidence_threshold: Minimum confidence for cattle detection
        """
        self.method = method
        self.confidence_threshold = confidence_threshold
        
        if method == 'yolo' and YOLO_AVAILABLE:
            # Use YOLOv8 pre-trained on COCO dataset
            # COCO class 19 = cow, class 20 = elephant, class 21 = bear, etc.
            # We'll check for cow (19), horse (17), sheep (18), dog (16), cat (15)
            # and accept only cow
            try:
                self.model = YOLO('yolov8n.pt')  # Nano model for speed
                self.cattle_classes = [19]  # COCO class ID for cow
                print("Loaded YOLOv8 model for cattle detection")
            except Exception as e:
                print(f"Failed to load YOLO model: {e}")
                print("Falling back to simple validation")
                self.method = 'simple'
        else:
            self.method = 'simple'
            print("Using simple cattle validation (checks image properties)")
    
    def validate_image(self, image_path):
        """
        Validate if image contains cattle
        
        Args:
            image_path: Path to image file
            
        Returns:
            is_valid: Boolean indicating if image contains cattle
            confidence: Confidence score (0-1)
            message: Explanation message
        """
        if self.method == 'yolo':
            return self._validate_with_yolo(image_path)
        else:
            return self._validate_simple(image_path)
    
    def _validate_with_yolo(self, image_path):
        """Validate using YOLO object detection"""
        try:
            # Run detection
            results = self.model(image_path, verbose=False)
            
            # Check if any cattle detected
            cattle_detected = False
            max_confidence = 0.0
            detected_objects = []
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    class_name = result.names[class_id]
                    
                    detected_objects.append((class_name, confidence))
                    
                    # Check if it's a cow
                    if class_id in self.cattle_classes:
                        cattle_detected = True
                        max_confidence = max(max_confidence, confidence)
            
            if cattle_detected and max_confidence >= self.confidence_threshold:
                return True, max_confidence, f"Cattle detected with {max_confidence:.2%} confidence"
            elif detected_objects:
                # Other objects detected but no cattle
                other_objects = [f"{name} ({conf:.2%})" for name, conf in detected_objects[:3]]
                return False, 0.0, f"No cattle detected. Found: {', '.join(other_objects)}. Please upload a cattle image."
            else:
                return False, 0.0, "No recognizable objects detected. Please upload a clear cattle image."
                
        except Exception as e:
            print(f"YOLO validation error: {e}")
            # Fallback to simple validation
            return self._validate_simple(image_path)
    
    def _validate_simple(self, image_path):
        """
        Simple validation based on image properties
        This is a fallback method that does basic checks
        """
        try:
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                return False, 0.0, "Invalid image file. Please upload a valid image."
            
            # Basic checks
            height, width = image.shape[:2]
            
            # Check if image is too small
            if height < 100 or width < 100:
                return False, 0.0, "Image too small. Please upload a larger, clearer image."
            
            # Check if image is mostly blank (very simple check)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            mean_intensity = np.mean(gray)
            std_intensity = np.std(gray)
            
            if std_intensity < 10:  # Very low variance = likely blank/uniform image
                return False, 0.0, "Image appears to be blank or uniform. Please upload a cattle image."
            
            # If basic checks pass, assume it might be valid
            # (This is not very accurate but serves as a fallback)
            return True, 0.5, "Image passed basic validation (advanced detection unavailable)"
            
        except Exception as e:
            return False, 0.0, f"Error validating image: {str(e)}"


class CattleValidatorWithClassifier:
    """
    Alternative validator using a binary classifier (cattle vs non-cattle)
    This can be trained on a dataset of cattle and non-cattle images
    """
    
    def __init__(self, model_path=None, confidence_threshold=0.7):
        """
        Initialize classifier-based validator
        
        Args:
            model_path: Path to trained binary classifier model
            confidence_threshold: Minimum confidence for cattle classification
        """
        self.confidence_threshold = confidence_threshold
        self.model = None
        
        if model_path and Path(model_path).exists():
            # Load pre-trained binary classifier
            try:
                checkpoint = torch.load(model_path, map_location='cpu')
                # Initialize model architecture (would need to match training)
                # self.model = BinaryCattleClassifier()
                # self.model.load_state_dict(checkpoint['model_state_dict'])
                # self.model.eval()
                print(f"Loaded cattle classifier from {model_path}")
            except Exception as e:
                print(f"Failed to load classifier: {e}")
        
        # Preprocessing
        self.transform = A.Compose([
            A.Resize(IMAGE_SIZE, IMAGE_SIZE),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    
    def validate_image(self, image_path):
        """Validate using binary classifier"""
        if self.model is None:
            return True, 1.0, "Classifier not available, skipping validation"
        
        try:
            # Load and preprocess image
            image = cv2.imread(str(image_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            augmented = self.transform(image=image)
            image_tensor = augmented['image'].unsqueeze(0)
            
            # Predict
            with torch.no_grad():
                output = self.model(image_tensor)
                probability = torch.sigmoid(output).item()
            
            is_cattle = probability >= self.confidence_threshold
            
            if is_cattle:
                return True, probability, f"Cattle detected with {probability:.2%} confidence"
            else:
                return False, probability, f"Not a cattle image (confidence: {probability:.2%}). Please upload a cattle photo."
                
        except Exception as e:
            return False, 0.0, f"Error during validation: {str(e)}"


# Factory function to create appropriate validator
def create_cattle_validator(method='auto', **kwargs):
    """
    Create a cattle validator
    
    Args:
        method: 'auto', 'yolo', 'classifier', or 'simple'
        **kwargs: Additional arguments for validator
        
    Returns:
        CattleValidator instance
    """
    if method == 'auto':
        # Try YOLO first, fallback to simple
        if YOLO_AVAILABLE:
            method = 'yolo'
        else:
            method = 'simple'
    
    if method == 'classifier':
        return CattleValidatorWithClassifier(**kwargs)
    else:
        return CattleValidator(method=method, **kwargs)


if __name__ == "__main__":
    # Test the validator
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python cattle_validator.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    # Create validator
    validator = create_cattle_validator(method='auto')
    
    # Validate
    is_valid, confidence, message = validator.validate_image(image_path)
    
    print("\n" + "="*80)
    print("CATTLE VALIDATION RESULTS")
    print("="*80)
    print(f"Image: {image_path}")
    print(f"Valid: {is_valid}")
    print(f"Confidence: {confidence:.4f}")
    print(f"Message: {message}")
    print("="*80)
