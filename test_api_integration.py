#!/usr/bin/env python3
"""
Test the complete API integration with a sample image
"""
import requests
import os
import json

def test_backend_health():
    """Test if backend is responding"""
    try:
        response = requests.get("http://127.0.0.1:8080/ping", timeout=5)
        if response.status_code == 200:
            print("✅ Backend health check passed")
            return True
        else:
            print(f"❌ Backend health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Backend health check failed: {e}")
        return False

def test_prediction_api():
    """Test the prediction API with a sample image"""
    try:
        # Find a test image
        test_files = [
            "reports/Confusion_Matrix_891de16d.png",
            "reports/ROC_Curve_891de16d.png",
            "webapp/frontend/public/favicon.svg"
        ]
        
        test_file = None
        for file_path in test_files:
            if os.path.exists(file_path):
                test_file = file_path
                break
        
        if not test_file:
            print("❌ No test image found")
            return False
        
        print(f"🔍 Testing with image: {test_file}")
        
        with open(test_file, 'rb') as f:
            files = {'file': (os.path.basename(test_file), f, 'image/png')}
            response = requests.post("http://127.0.0.1:8080/predict", files=files, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Prediction API test passed")
            print(f"   Predicted class: {result.get('predicted_class', 'N/A')}")
            print(f"   Confidence: {result.get('confidence', 'N/A')}%")
            print(f"   GradCAM present: {'Yes' if result.get('gradcam') else 'No'}")
            if result.get('gradcam'):
                print(f"   GradCAM length: {len(result['gradcam'])} characters")
            return True
        else:
            print(f"❌ Prediction API test failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Prediction API test failed: {e}")
        return False

def test_model_details_api():
    """Test the model details API"""
    try:
        response = requests.get("http://127.0.0.1:8080/model-details", timeout=5)
        if response.status_code == 200:
            result = response.json()
            print("✅ Model details API test passed")
            print(f"   Accuracy: {result.get('accuracy', 'N/A')}")
            return True
        else:
            print(f"⚠️ Model details API returned: {response.status_code}")
            return True  # This is optional, so don't fail the test
    except Exception as e:
        print(f"⚠️ Model details API test failed: {e}")
        return True  # This is optional, so don't fail the test

if __name__ == "__main__":
    print("=== API Integration Test ===")
    
    # Test 1: Backend health
    if not test_backend_health():
        print("\n❌ Backend is not responding. Make sure it's running on port 8080.")
        exit(1)
    
    # Test 2: Model details (optional)
    test_model_details_api()
    
    # Test 3: Prediction API
    if not test_prediction_api():
        print("\n❌ Prediction API test failed.")
        exit(1)
    
    print("\n🎉 All API integration tests passed!")
    print("\nYou can now:")
    print("1. Open http://localhost:5173 in your browser")
    print("2. Upload a brain scan image")
    print("3. View the classification results and GradCAM visualization")
