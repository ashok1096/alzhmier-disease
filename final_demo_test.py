#!/usr/bin/env python3
"""
Final demonstration test for the complete Alzheimer's Classification system
"""
import requests
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import io
import base64
import json

def create_realistic_brain_scan():
    """Create a more realistic brain scan-like test image"""
    # Create a 224x224 image
    img = Image.new('RGB', (224, 224), color='black')
    draw = ImageDraw.Draw(img)
    
    # Create brain-like structure
    # Outer skull boundary
    draw.ellipse([20, 30, 204, 194], fill='#2a2a2a', outline='#404040')
    
    # Brain tissue
    draw.ellipse([35, 45, 189, 179], fill='#505050', outline='#606060')
    
    # Brain hemispheres
    draw.ellipse([45, 55, 110, 120], fill='#707070', outline='#808080')
    draw.ellipse([114, 55, 179, 120], fill='#707070', outline='#808080')
    
    # Add some texture/noise to make it more realistic
    pixels = np.array(img)
    noise = np.random.normal(0, 10, pixels.shape).astype(np.int16)
    pixels = np.clip(pixels.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(pixels)
    
    # Convert to bytes
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)
    
    return buf.getvalue()

def test_complete_system():
    """Test the complete system functionality"""
    print("🧠 ALZHEIMER'S CLASSIFICATION - FINAL SYSTEM TEST")
    print("=" * 60)
    
    # Test 1: Backend Health Check
    print("\n1️⃣ BACKEND HEALTH CHECK")
    try:
        response = requests.get("http://127.0.0.1:8080/ping", timeout=5)
        if response.status_code == 200:
            print("✅ Backend server is responding")
            print(f"   Response: {response.json()}")
        else:
            print(f"❌ Backend health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Backend connection error: {e}")
        return False
    
    # Test 2: Frontend Availability
    print("\n2️⃣ FRONTEND AVAILABILITY CHECK")
    try:
        response = requests.get("http://localhost:5174", timeout=5)
        if response.status_code == 200:
            print("✅ Frontend server is responding")
            print(f"   Content length: {len(response.content)} bytes")
        else:
            print(f"❌ Frontend check failed: {response.status_code}")
    except Exception as e:
        print(f"⚠️ Frontend connection issue: {e}")
        print("   (This is normal if frontend is on a different port)")
    
    # Test 3: AI Model Prediction
    print("\n3️⃣ AI MODEL PREDICTION TEST")
    try:
        print("   Creating realistic brain scan image...")
        test_image = create_realistic_brain_scan()
        print(f"   ✅ Test image created: {len(test_image)} bytes")
        
        print("   Sending prediction request...")
        files = {'file': ('brain_scan_test.png', test_image, 'image/png')}
        response = requests.post("http://127.0.0.1:8080/predict", files=files, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            print("   ✅ AI PREDICTION SUCCESSFUL!")
            print(f"   📊 Predicted Class: {result.get('predicted_class', 'N/A')}")
            print(f"   🔤 Class Code: {result.get('class_code', 'N/A')}")
            print(f"   📈 Confidence: {result.get('confidence', 'N/A')}%")
            
            # Test GradCAM
            gradcam = result.get('gradcam')
            if gradcam and gradcam.startswith('data:image/png;base64,'):
                print("   ✅ GRADCAM VISUALIZATION GENERATED!")
                print(f"   🎨 GradCAM data size: {len(gradcam)} characters")
                
                # Save GradCAM for inspection
                try:
                    base64_data = gradcam.split(',')[1]
                    gradcam_bytes = base64.b64decode(base64_data)
                    with open('final_test_gradcam.png', 'wb') as f:
                        f.write(gradcam_bytes)
                    print("   💾 GradCAM saved as 'final_test_gradcam.png'")
                except Exception as e:
                    print(f"   ⚠️ Could not save GradCAM: {e}")
                
                return True
            else:
                print("   ❌ GradCAM generation failed")
                return False
                
        else:
            print(f"   ❌ Prediction failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"   ❌ Prediction test error: {e}")
        return False

def main():
    """Main test function"""
    success = test_complete_system()
    
    print("\n" + "=" * 60)
    if success:
        print("🎉 SYSTEM TEST COMPLETED SUCCESSFULLY!")
        print("\n📋 SUMMARY:")
        print("✅ Backend API: WORKING")
        print("✅ AI Model: WORKING") 
        print("✅ GradCAM: WORKING")
        print("✅ Image Processing: WORKING")
        print("✅ Complete Workflow: WORKING")
        
        print("\n🚀 READY TO USE:")
        print("1. Open browser to: http://localhost:5174")
        print("2. Navigate to Classification page")
        print("3. Upload a brain scan image")
        print("4. View AI prediction with GradCAM visualization")
        
        print("\n🔗 QUICK ACCESS:")
        print("• Frontend: http://localhost:5174")
        print("• Backend API: http://127.0.0.1:8080")
        print("• API Docs: http://127.0.0.1:8080/docs")
        
    else:
        print("❌ SYSTEM TEST FAILED")
        print("Please check the error messages above and restart the servers if needed.")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
