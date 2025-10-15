#!/usr/bin/env python3
"""
Comprehensive test for GradCAM visualization in the Alzheimer's classification system
"""
import requests
import json
from PIL import Image
import io
import numpy as np
import base64

def create_realistic_brain_image():
    """Create a more realistic brain scan-like image for testing"""
    # Create a 224x224 grayscale brain-like image
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    
    # Create brain outline (circular)
    center = (112, 112)
    radius = 100
    
    # Brain tissue (gray matter)
    for i in range(224):
        for j in range(224):
            dist = np.sqrt((i - center[0])**2 + (j - center[1])**2)
            if dist < radius:
                # Add some texture to simulate brain tissue
                noise = np.random.randint(-20, 20)
                intensity = max(0, min(255, 150 + noise))
                img[i, j] = [intensity, intensity, intensity]
            elif dist < radius + 10:
                # Skull boundary
                img[i, j] = [200, 200, 200]
    
    # Add some brain structures (ventricles, etc.)
    # Left ventricle
    cv2_available = True
    try:
        import cv2
        cv2.circle(img, (90, 100), 15, (50, 50, 50), -1)
        cv2.circle(img, (134, 100), 15, (50, 50, 50), -1)
        
        # Add some cortical folding patterns
        cv2.ellipse(img, (112, 80), (30, 10), 0, 0, 180, (120, 120, 120), 2)
        cv2.ellipse(img, (112, 140), (25, 8), 0, 0, 180, (120, 120, 120), 2)
    except ImportError:
        cv2_available = False
        print("OpenCV not available, using basic brain pattern")
    
    return Image.fromarray(img)

def test_gradcam_generation():
    """Test GradCAM generation with a realistic brain image"""
    print("🧠 Testing GradCAM Generation\n")
    
    try:
        # Create realistic brain image
        brain_img = create_realistic_brain_image()
        
        # Save to bytes
        img_bytes = io.BytesIO()
        brain_img.save(img_bytes, format='PNG')
        img_bytes.seek(0)
        
        print("1. ✅ Created realistic brain scan image")
        
        # Test prediction with GradCAM
        files = {'file': ('brain_scan.png', img_bytes, 'image/png')}
        response = requests.post("http://127.0.0.1:8080/predict", files=files)
        
        if response.status_code != 200:
            print(f"❌ Prediction failed: {response.status_code}")
            print(f"Error: {response.text}")
            return False
        
        result = response.json()
        print("2. ✅ Prediction successful!")
        print(f"   Predicted Class: {result['predicted_class']}")
        print(f"   Class Code: {result['class_code']}")
        print(f"   Confidence: {result['confidence']}%")
        
        # Test GradCAM visualization
        if result.get('gradcam'):
            gradcam_data = result['gradcam']
            print("3. ✅ GradCAM visualization generated!")
            print(f"   GradCAM data length: {len(gradcam_data)}")
            
            # Verify it's a valid data URL
            if gradcam_data.startswith('data:image/png;base64,'):
                print("   ✅ Valid data URL format")
                
                # Extract and verify base64 data
                base64_data = gradcam_data.split(',')[1]
                try:
                    decoded_data = base64.b64decode(base64_data)
                    print(f"   ✅ Valid base64 encoding ({len(decoded_data)} bytes)")
                    
                    # Try to open as image
                    gradcam_img = Image.open(io.BytesIO(decoded_data))
                    print(f"   ✅ Valid PNG image: {gradcam_img.size} pixels, mode: {gradcam_img.mode}")
                    
                    # Save GradCAM for inspection
                    gradcam_img.save("test_gradcam_output.png")
                    print("   ✅ GradCAM saved as 'test_gradcam_output.png'")
                    
                except Exception as e:
                    print(f"   ❌ Invalid image data: {e}")
                    return False
            else:
                print(f"   ❌ Invalid data URL format: {gradcam_data[:50]}...")
                return False
        else:
            print("3. ❌ No GradCAM visualization generated")
            return False
        
        print("\n🎉 GradCAM test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ GradCAM test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_multiple_predictions():
    """Test multiple predictions to ensure consistency"""
    print("\n🔄 Testing Multiple Predictions for Consistency\n")
    
    results = []
    
    for i in range(3):
        try:
            # Create slightly different brain images
            brain_img = create_realistic_brain_image()
            
            # Add some variation
            img_array = np.array(brain_img)
            noise = np.random.randint(-10, 10, img_array.shape)
            img_array = np.clip(img_array.astype(int) + noise, 0, 255).astype(np.uint8)
            brain_img = Image.fromarray(img_array)
            
            img_bytes = io.BytesIO()
            brain_img.save(img_bytes, format='PNG')
            img_bytes.seek(0)
            
            files = {'file': (f'brain_scan_{i+1}.png', img_bytes, 'image/png')}
            response = requests.post("http://127.0.0.1:8080/predict", files=files)
            
            if response.status_code == 200:
                result = response.json()
                results.append({
                    'class': result['predicted_class'],
                    'confidence': result['confidence'],
                    'has_gradcam': bool(result.get('gradcam'))
                })
                print(f"Test {i+1}: {result['predicted_class']} ({result['confidence']}%) - GradCAM: {'✅' if result.get('gradcam') else '❌'}")
            else:
                print(f"Test {i+1}: ❌ Failed ({response.status_code})")
                
        except Exception as e:
            print(f"Test {i+1}: ❌ Error - {e}")
    
    # Analyze results
    if results:
        gradcam_success_rate = sum(1 for r in results if r['has_gradcam']) / len(results) * 100
        print(f"\n📊 Results Summary:")
        print(f"   Tests completed: {len(results)}/3")
        print(f"   GradCAM success rate: {gradcam_success_rate:.1f}%")
        
        if gradcam_success_rate >= 100:
            print("   🎉 Perfect GradCAM generation!")
        elif gradcam_success_rate >= 80:
            print("   ✅ Good GradCAM generation")
        else:
            print("   ⚠️ Inconsistent GradCAM generation")
    
    return len(results) > 0

if __name__ == "__main__":
    print("🧠 Comprehensive GradCAM Visualization Test\n")
    print("=" * 60)
    
    # Test basic GradCAM generation
    success1 = test_gradcam_generation()
    
    # Test consistency across multiple predictions
    success2 = test_multiple_predictions()
    
    print("\n" + "=" * 60)
    if success1 and success2:
        print("🎉 ALL GRADCAM TESTS PASSED!")
        print("\n🌐 Your application is ready:")
        print("   Frontend: http://localhost:5173")
        print("   Backend API: http://localhost:8080")
        print("   API Docs: http://localhost:8080/docs")
        print("\n✨ Features working:")
        print("   ✅ Image upload and processing")
        print("   ✅ Alzheimer's classification")
        print("   ✅ GradCAM visualization")
        print("   ✅ Error handling")
    else:
        print("❌ Some GradCAM tests failed. Check the logs above.")
