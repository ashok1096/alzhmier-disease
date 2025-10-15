#!/usr/bin/env python3
"""
Test script to verify Grad-CAM generation and visualization pipeline
"""
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), './')))

import requests
import json
from PIL import Image
import io
import numpy as np
import base64

def create_test_brain_image():
    """Create a synthetic brain scan image for testing"""
    # Create a 224x224 RGB image with brain-like patterns
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    
    # Add brain tissue patterns
    center_x, center_y = 112, 112
    for i in range(224):
        for j in range(224):
            dist = np.sqrt((i - center_x)**2 + (j - center_y)**2)
            if dist < 80:
                # Brain tissue - lighter gray
                img[i, j] = [180, 180, 180]
            elif dist < 100:
                # Skull - darker gray
                img[i, j] = [100, 100, 100]
            else:
                # Background - black
                img[i, j] = [20, 20, 20]
    
    # Add some texture to make it more realistic
    noise = np.random.randint(-20, 20, (224, 224, 3))
    img = np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)
    
    return Image.fromarray(img)

def test_gradcam_backend():
    """Test the backend Grad-CAM generation directly"""
    print("🧠 Testing Grad-CAM Backend Generation\n")
    
    try:
        # Import the predictor directly
        from webapp.backend.predictor import predict, preprocess_image, generate_gradcam
        
        # Create test image
        test_img = create_test_brain_image()
        img_bytes = io.BytesIO()
        test_img.save(img_bytes, format='PNG')
        img_bytes = img_bytes.getvalue()
        
        print(f"1. ✅ Created test image: {len(img_bytes)} bytes")
        
        # Test preprocessing
        processed_img = preprocess_image(img_bytes)
        print(f"2. ✅ Preprocessed image shape: {processed_img.shape}")
        
        # Test Grad-CAM generation directly
        gradcam_result = generate_gradcam(processed_img, 0)  # Test with class index 0
        if gradcam_result:
            print(f"3. ✅ Grad-CAM generated: {len(gradcam_result)} characters")
            print(f"   Starts with: {gradcam_result[:50]}...")
            
            # Verify it's a valid data URL
            if gradcam_result.startswith('data:image/png;base64,'):
                print("   ✅ Valid data URL format")
                
                # Try to decode the base64 part
                base64_part = gradcam_result.split(',')[1]
                try:
                    decoded = base64.b64decode(base64_part)
                    print(f"   ✅ Base64 decodes to {len(decoded)} bytes")
                    
                    # Try to open as image
                    test_decode = Image.open(io.BytesIO(decoded))
                    print(f"   ✅ Valid PNG image: {test_decode.size}")
                except Exception as e:
                    print(f"   ❌ Base64 decode error: {e}")
            else:
                print("   ❌ Invalid data URL format")
        else:
            print("3. ❌ Grad-CAM generation failed (returned None)")
        
        # Test full prediction pipeline
        result = predict(img_bytes)
        print(f"4. ✅ Full prediction result:")
        print(f"   Class: {result['predicted_class']}")
        print(f"   Confidence: {result['confidence']}%")
        print(f"   Grad-CAM present: {'Yes' if result.get('gradcam') else 'No'}")
        
        return result
        
    except Exception as e:
        print(f"❌ Backend test failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_gradcam_api():
    """Test the API endpoint"""
    print("\n🌐 Testing Grad-CAM API Endpoint\n")
    
    try:
        # Test backend health first
        response = requests.get("http://127.0.0.1:8080/ping", timeout=5)
        if response.status_code != 200:
            print("❌ Backend not running. Start with: uvicorn webapp.backend.main:app --host 0.0.0.0 --port 8080")
            return None
        print("1. ✅ Backend is running")
        
        # Create test image
        test_img = create_test_brain_image()
        img_bytes = io.BytesIO()
        test_img.save(img_bytes, format='PNG')
        img_bytes.seek(0)
        
        # Send prediction request
        files = {'file': ('test_brain.png', img_bytes, 'image/png')}
        response = requests.post("http://127.0.0.1:8080/predict", files=files, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            print("2. ✅ API prediction successful")
            print(f"   Class: {result.get('predicted_class', 'N/A')}")
            print(f"   Confidence: {result.get('confidence', 'N/A')}%")
            
            gradcam = result.get('gradcam')
            if gradcam:
                print(f"   Grad-CAM: {len(gradcam)} characters")
                print(f"   Starts with: {gradcam[:50]}...")
                
                if gradcam.startswith('data:image/png;base64,'):
                    print("   ✅ Valid data URL format")
                else:
                    print("   ❌ Invalid data URL format")
            else:
                print("   ❌ No Grad-CAM in response")
            
            return result
        else:
            print(f"2. ❌ API request failed: {response.status_code}")
            try:
                error_detail = response.json()
                print(f"   Error: {error_detail}")
            except:
                print(f"   Raw response: {response.text}")
            return None
            
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to backend. Make sure it's running on port 8080")
        return None
    except Exception as e:
        print(f"❌ API test failed: {e}")
        return None

def save_gradcam_test_image(gradcam_data_url, filename="test_gradcam_output.png"):
    """Save Grad-CAM result to file for visual inspection"""
    try:
        if gradcam_data_url and gradcam_data_url.startswith('data:image/png;base64,'):
            base64_part = gradcam_data_url.split(',')[1]
            decoded = base64.b64decode(base64_part)
            
            with open(filename, 'wb') as f:
                f.write(decoded)
            print(f"✅ Grad-CAM saved to: {filename}")
            return True
    except Exception as e:
        print(f"❌ Failed to save Grad-CAM: {e}")
    return False

def main():
    print("🔬 Comprehensive Grad-CAM Test Suite")
    print("=" * 50)
    
    # Test 1: Backend direct test
    backend_result = test_gradcam_backend()
    
    # Test 2: API endpoint test
    api_result = test_gradcam_api()
    
    # Save test images if available
    print("\n💾 Saving Test Results\n")
    
    if backend_result and backend_result.get('gradcam'):
        save_gradcam_test_image(backend_result['gradcam'], "backend_gradcam_test.png")
    
    if api_result and api_result.get('gradcam'):
        save_gradcam_test_image(api_result['gradcam'], "api_gradcam_test.png")
    
    # Summary
    print("\n📋 Test Summary")
    print("=" * 30)
    print(f"Backend Test: {'✅ PASS' if backend_result else '❌ FAIL'}")
    print(f"API Test: {'✅ PASS' if api_result else '❌ FAIL'}")
    
    if backend_result and backend_result.get('gradcam'):
        print("✅ Grad-CAM generation working")
    else:
        print("❌ Grad-CAM generation failed")
        print("\n🔧 Troubleshooting Tips:")
        print("1. Check if the model has convolutional layers")
        print("2. Verify model loading in params.yaml")
        print("3. Check backend logs for specific error messages")
        print("4. Ensure TensorFlow/Keras versions are compatible")

if __name__ == "__main__":
    main()
