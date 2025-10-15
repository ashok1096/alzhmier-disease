#!/usr/bin/env python3
"""
Direct API test to check GradCAM response
"""
import requests
import json
from PIL import Image
import io
import numpy as np

def test_api_gradcam():
    print("🧪 Testing API GradCAM Response")
    print("=" * 40)
    
    try:
        # Create a simple test image
        img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        
        # Convert to bytes
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='PNG')
        img_bytes.seek(0)
        
        print(f"✅ Created test image: {img_bytes.getbuffer().nbytes} bytes")
        
        # Send to API
        files = {'file': ('test.png', img_bytes, 'image/png')}
        response = requests.post("http://127.0.0.1:8080/predict", files=files, timeout=30)
        
        print(f"📡 Response status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ API Response received")
            print(f"   Keys: {list(result.keys())}")
            
            for key, value in result.items():
                if key == 'gradcam':
                    if value:
                        print(f"   {key}: {type(value)} (length: {len(value)})")
                        print(f"   gradcam starts: {value[:50]}...")
                        print(f"   is data URL: {str(value).startswith('data:image/')}")
                    else:
                        print(f"   {key}: {value} (NULL/EMPTY)")
                else:
                    print(f"   {key}: {value}")
            
            return result.get('gradcam') is not None
        else:
            print(f"❌ API Error: {response.status_code}")
            try:
                error_data = response.json()
                print(f"   Error: {error_data}")
            except:
                print(f"   Raw response: {response.text}")
            return False
            
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API. Is the backend running on port 8080?")
        return False
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_api_gradcam()
    print(f"\n{'✅ GradCAM API WORKING' if success else '❌ GradCAM API FAILED'}")
