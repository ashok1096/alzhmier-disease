#!/usr/bin/env python3
"""
Test script to verify frontend-backend API connectivity
"""
import requests
import json
from PIL import Image
import io
import numpy as np

# Test backend connectivity
def test_backend_connection():
    try:
        # Test ping endpoint
        response = requests.get("http://127.0.0.1:8080/ping")
        print(f"✅ Ping test: {response.status_code} - {response.text}")
        
        # Test CORS headers
        print(f"✅ CORS headers: {response.headers.get('access-control-allow-origin', 'Not set')}")
        
        return True
    except Exception as e:
        print(f"❌ Backend connection failed: {e}")
        return False

# Test image upload
def test_image_upload():
    try:
        # Create a simple test image
        img = Image.new('RGB', (224, 224), color='red')
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='PNG')
        img_bytes.seek(0)
        
        # Test file upload
        files = {'file': ('test.png', img_bytes, 'image/png')}
        response = requests.post("http://127.0.0.1:8080/test-upload", files=files)
        
        print(f"✅ File upload test: {response.status_code}")
        print(f"Response: {response.json()}")
        
        return True
    except Exception as e:
        print(f"❌ File upload test failed: {e}")
        return False

# Test prediction endpoint
def test_prediction():
    try:
        # Create a simple test image
        img = Image.new('RGB', (224, 224), color='blue')
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='PNG')
        img_bytes.seek(0)
        
        # Test prediction
        files = {'file': ('brain_scan.png', img_bytes, 'image/png')}
        response = requests.post("http://127.0.0.1:8080/predict", files=files)
        
        print(f"✅ Prediction test: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"Prediction result: {json.dumps(result, indent=2)}")
        else:
            print(f"Error response: {response.text}")
        
        return response.status_code == 200
    except Exception as e:
        print(f"❌ Prediction test failed: {e}")
        return False

if __name__ == "__main__":
    print("🧪 Testing Frontend-Backend API Connectivity\n")
    
    print("1. Testing backend connection...")
    test_backend_connection()
    
    print("\n2. Testing file upload...")
    test_image_upload()
    
    print("\n3. Testing prediction endpoint...")
    test_prediction()
    
    print("\n✅ All tests completed!")
