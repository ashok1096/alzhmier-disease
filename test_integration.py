#!/usr/bin/env python3
"""
Test script to verify backend integration and GradCAM functionality
"""
import requests
import numpy as np
from PIL import Image
import io
import base64

def create_test_image():
    """Create a simple test brain scan-like image"""
    # Create a 224x224 RGB image with some brain-like patterns
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    
    # Add some circular patterns to simulate brain structure
    center = (112, 112)
    for radius in [50, 70, 90]:
        y, x = np.ogrid[:224, :224]
        mask = (x - center[0])**2 + (y - center[1])**2 <= radius**2
        img[mask] = [100 + radius, 100 + radius, 100 + radius]
    
    # Add some noise
    noise = np.random.randint(0, 50, (224, 224, 3))
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    return Image.fromarray(img)

def test_backend_integration():
    """Test the complete backend integration"""
    print("🔍 Testing Backend Integration...")
    
    # Test health check
    try:
        response = requests.get("http://127.0.0.1:8080/ping")
        print(f"✅ Health Check: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"❌ Health Check Failed: {e}")
        return False
    
    # Test model details
    try:
        response = requests.get("http://127.0.0.1:8080/model-details")
        if response.status_code == 200:
            details = response.json()
            print(f"✅ Model Details: Accuracy {details['accuracy']}%")
        else:
            print(f"❌ Model Details Failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Model Details Error: {e}")
    
    # Test prediction with GradCAM
    try:
        print("🔍 Creating test image...")
        test_img = create_test_image()
        
        # Convert to bytes
        img_buffer = io.BytesIO()
        test_img.save(img_buffer, format='PNG')
        img_buffer.seek(0)
        
        print("🔍 Sending prediction request...")
        files = {'file': ('test_brain.png', img_buffer, 'image/png')}
        response = requests.post("http://127.0.0.1:8080/predict", files=files)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Prediction Success:")
            print(f"   - Class: {result['predicted_class']}")
            print(f"   - Confidence: {result['confidence']}%")
            print(f"   - Code: {result['class_code']}")
            
            # Check GradCAM
            if result.get('gradcam'):
                gradcam_data = result['gradcam']
                print(f"   - GradCAM: ✅ Generated ({len(gradcam_data)} chars)")
                
                # Verify it's a valid base64 image
                if gradcam_data.startswith('data:image/png;base64,'):
                    print("   - GradCAM Format: ✅ Valid data URL")
                    
                    # Try to decode and save for verification
                    try:
                        base64_data = gradcam_data.split(',')[1]
                        img_data = base64.b64decode(base64_data)
                        
                        with open('integration_test_gradcam.png', 'wb') as f:
                            f.write(img_data)
                        print("   - GradCAM Saved: ✅ integration_test_gradcam.png")
                        
                    except Exception as e:
                        print(f"   - GradCAM Decode Error: ❌ {e}")
                else:
                    print(f"   - GradCAM Format: ❌ Invalid format")
            else:
                print(f"   - GradCAM: ❌ Not generated")
                
        else:
            print(f"❌ Prediction Failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Prediction Error: {e}")
        return False
    
    print("\n🎉 Backend Integration Test Complete!")
    return True

if __name__ == "__main__":
    test_backend_integration()
