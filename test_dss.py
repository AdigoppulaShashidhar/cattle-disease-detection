"""
Test script for Veterinary Decision Support System
Verifies all components are working correctly
"""

import sys
import os
from pathlib import Path

print("=" * 80)
print("VETERINARY DSS - SYSTEM TEST")
print("=" * 80)
print()

# Test 1: Check if knowledge base exists
print("[Test 1/5] Checking knowledge base...")
kb_path = Path("knowledge_base.json")
if kb_path.exists():
    print("✓ knowledge_base.json found")
    try:
        import json
        with open(kb_path, 'r') as f:
            kb = json.load(f)
        print(f"✓ Knowledge base loaded successfully")
        print(f"  Diseases: {list(kb['diseases'].keys())}")
    except Exception as e:
        print(f"✗ Error loading knowledge base: {e}")
        sys.exit(1)
else:
    print("✗ knowledge_base.json not found!")
    sys.exit(1)

print()

# Test 2: Check if decision engine works
print("[Test 2/5] Testing decision engine...")
try:
    from decision_engine import VeterinaryDecisionEngine
    
    engine = VeterinaryDecisionEngine()
    print("✓ Decision engine initialized")
    
    # Test report generation
    report = engine.generate_decision_report(
        disease="Lumpy Skin Disease",
        confidence=0.87,
        probabilities={
            "Lumpy Skin Disease": 0.87,
            "Healthy": 0.10,
            "Foot and Mouth Disease": 0.03
        }
    )
    print("✓ Decision report generated successfully")
    print(f"  Risk Level: {report['risk_assessment']['level']}")
    print(f"  Urgency: {report['risk_assessment']['urgency']}")
    
except Exception as e:
    print(f"✗ Decision engine test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()

# Test 3: Check if cattle validator exists
print("[Test 3/5] Checking cattle validator...")
try:
    from cattle_validator import create_cattle_validator
    print("✓ Cattle validator module found")
except Exception as e:
    print(f"✗ Cattle validator import failed: {e}")
    sys.exit(1)

print()

# Test 4: Check if inference module exists
print("[Test 4/5] Checking inference module...")
try:
    from inference import CattleDiseasePredictor
    print("✓ Inference module found")
except Exception as e:
    print(f"✗ Inference module import failed: {e}")
    sys.exit(1)

print()

# Test 5: Check if disease detection module exists
print("[Test 5/5] Checking disease detection module...")
try:
    from disease_detection import VeterinaryDSS
    print("✓ Disease detection module found")
    
    # Note: We don't initialize it here because it requires the model files
    print("  (Model initialization skipped - requires trained model)")
    
except Exception as e:
    print(f"✗ Disease detection module import failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()
print("=" * 80)
print("✓✓✓ ALL TESTS PASSED ✓✓✓")
print("=" * 80)
print()
print("The Veterinary Decision Support System is ready to use!")
print()
print("Next steps:")
print("  1. Ensure your trained model is in the models/ directory")
print("  2. Test with a cattle image:")
print("     python disease_detection.py --image path/to/cattle.jpg")
print("  3. Or start the web application:")
print("     .\\start_app.bat")
print()
print("=" * 80)
