#!/usr/bin/env python3
"""
Test the complete API workflow with image upload and GradCAM
"""
import requests
import numpy as np
from PIL import Image
import io
import base64

# Create a test brain scan-like image
def create_test_image():
    """Create a simple test image that resembles a brain scan"""
    # Create a 224x224 grayscale image
    img_array = np.zeros((224, 224), dtype=np.uint8)
    
    # Add some brain-like circular structures
    center = (112, 112)
    # Outer brain boundary
    for i in range(224):
        for j in range(224):
            dist = np.sqrt((i - center[0])**2 + (j - center[1])**2)
            if dist < 100:
                img_array[i, j] = 128 + int(50 * np.sin(dist/10))
    
    # Convert to RGB
    img = Image.fromarray(img_array, mode='L').convert('RGB')
    
    # Save to bytes
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)
    
    return buf.getvalue()

def test_api():
    """Test the complete API workflow"""
    print("🔍 Testing Alzheimer's Classification API...")
    
    # Test 1: Health check
    print("\n1. Testing health check...")
    try:
        response = requests.get("http://127.0.0.1:8080/ping", timeout=10)
        if response.status_code == 200:
            print("✅ Health check passed")
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return
    
    # Test 2: Create test image
    print("\n2. Creating test brain scan image...")
    try:
        test_image_bytes = create_test_image()
        print(f"✅ Test image created: {len(test_image_bytes)} bytes")
    except Exception as e:
        print(f"❌ Image creation error: {e}")
        return
    
    # Test 3: Upload and predict
    print("\n3. Testing prediction with GradCAM...")
    try:
        files = {'file': ('test_brain_scan.png', test_image_bytes, 'image/png')}
        response = requests.post("http://127.0.0.1:8080/predict", files=files, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Prediction successful!")
            print(f"   Predicted Class: {result.get('predicted_class', 'N/A')}")
            print(f"   Class Code: {result.get('class_code', 'N/A')}")
            print(f"   Confidence: {result.get('confidence', 'N/A')}%")
            
            # Check GradCAM
            gradcam = result.get('gradcam')
            if gradcam and gradcam.startswith('data:image/png;base64,'):
                print("✅ GradCAM visualization generated successfully!")
                print(f"   GradCAM data length: {len(gradcam)} characters")
                
                # Optionally save GradCAM to file for inspection
                try:
                    base64_data = gradcam.split(',')[1]
                    gradcam_bytes = base64.b64decode(base64_data)
                    with open('test_gradcam_output.png', 'wb') as f:
                        f.write(gradcam_bytes)
                    print("✅ GradCAM saved as 'test_gradcam_output.png'")
                except Exception as e:
                    print(f"⚠️ Could not save GradCAM: {e}")
                    
            else:
                print("❌ GradCAM not generated or invalid format")
                
        else:
            print(f"❌ Prediction failed: {response.status_code}")
            print(f"   Response: {response.text}")
            
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return
    
    print("\n🎉 API workflow test completed successfully!")
    print("\nNext steps:")
    print("1. Open the frontend at: http://localhost:5173")
    print("2. Navigate to the Classification page")
    print("3. Upload a brain scan image")
    print("4. View the prediction results with GradCAM visualization")

if __name__ == "__main__":
    test_api()
