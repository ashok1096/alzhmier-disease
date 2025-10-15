#!/usr/bin/env python3
"""
Test the FastAPI prediction endpoint directly
"""
import requests
import json

def test_api():
    # Test ping endpoint
    print("Testing /ping endpoint...")
    try:
        response = requests.get("http://127.0.0.1:8000/ping")
        print(f"Ping response: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"Ping failed: {e}")
        return False
    
    # Test predict endpoint
    print("\nTesting /predict endpoint...")
    try:
        with open("reports/Confusion_Matrix_891de16d.png", "rb") as f:
            files = {"file": ("test.png", f, "image/png")}
            response = requests.post("http://127.0.0.1:8000/predict", files=files)
        
        print(f"Predict response status: {response.status_code}")
        print(f"Predict response headers: {dict(response.headers)}")
        print(f"Predict response text: {response.text}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"Prediction result: {json.dumps(result, indent=2)}")
            return True
        else:
            print(f"Error: {response.status_code} - {response.text}")
            return False
            
    except Exception as e:
        print(f"Predict failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("=== API Test ===")
    success = test_api()
    if success:
        print("\n[OK] API test successful!")
    else:
        print("\n[ERROR] API test failed!")
