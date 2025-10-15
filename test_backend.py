#!/usr/bin/env python3
"""
Test script to debug the backend prediction issue
"""
import sys
import os
sys.path.append('.')

def test_model_loading():
    try:
        print("Testing model loading...")
        from webapp.backend.predictor import get_model
        model = get_model()
        print(f"[OK] Model loaded successfully")
        print(f"  Input shape: {model.input_shape}")
        print(f"  Output shape: {model.output_shape}")
        return model
    except Exception as e:
        print(f"[ERROR] Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_image_preprocessing():
    try:
        print("\nTesting image preprocessing...")
        from webapp.backend.predictor import preprocess_image
        
        # Test with a simple PNG file
        test_file = "reports/Confusion_Matrix_891de16d.png"
        if not os.path.exists(test_file):
            print(f"[ERROR] Test file not found: {test_file}")
            return None
            
        with open(test_file, 'rb') as f:
            image_bytes = f.read()
        
        print(f"  File size: {len(image_bytes)} bytes")
        image_array = preprocess_image(image_bytes)
        print(f"[OK] Image preprocessed successfully")
        print(f"  Shape: {image_array.shape}")
        print(f"  Min/Max values: {image_array.min():.3f} / {image_array.max():.3f}")
        return image_array
    except Exception as e:
        print(f"[ERROR] Error preprocessing image: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_prediction():
    try:
        print("\nTesting full prediction...")
        from webapp.backend.predictor import predict
        
        test_file = "reports/Confusion_Matrix_891de16d.png"
        if not os.path.exists(test_file):
            print(f"[ERROR] Test file not found: {test_file}")
            return None
            
        with open(test_file, 'rb') as f:
            image_bytes = f.read()
        
        result = predict(image_bytes)
        print(f"[OK] Prediction successful")
        print(f"  Result: {result}")
        return result
    except Exception as e:
        print(f"[ERROR] Error during prediction: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    print("=== Backend Debug Test ===")
    
    # Test 1: Model loading
    model = test_model_loading()
    if model is None:
        sys.exit(1)
    
    # Test 2: Image preprocessing
    image_array = test_image_preprocessing()
    if image_array is None:
        sys.exit(1)
    
    # Test 3: Full prediction
    result = test_prediction()
    if result is None:
        sys.exit(1)
    
    print("\n[OK] All tests passed!")
