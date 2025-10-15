#!/usr/bin/env python3
"""
Quick Grad-CAM debug script
"""
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), './')))

def debug_gradcam():
    try:
        from webapp.backend.predictor import model, generate_gradcam, preprocess_image
        import numpy as np
        from PIL import Image
        import io
        
        print("🔍 GRAD-CAM DEBUG")
        print("=" * 40)
        
        # Check model
        print(f"✅ Model loaded: {type(model)}")
        print(f"✅ Model input shape: {model.input.shape}")
        print(f"✅ Model output shape: {model.output.shape}")
        
        # List all layers
        print(f"\n🏗️ Model layers ({len(model.layers)} total):")
        conv_layers = []
        for i, layer in enumerate(model.layers):
            try:
                shape = layer.output.shape
                is_4d = len(shape) == 4
                print(f"{i:2d}. {layer.name:25s} | {layer.__class__.__name__:15s} | {str(shape):20s} {'✅' if is_4d else ''}")
                if is_4d:
                    conv_layers.append(layer.name)
            except:
                print(f"{i:2d}. {layer.name:25s} | {layer.__class__.__name__:15s} | ERROR")
        
        print(f"\n🎯 Found {len(conv_layers)} 4D layers: {conv_layers}")
        
        # Create test image
        test_img = np.random.random((224, 224, 3)) * 255
        test_img = test_img.astype(np.uint8)
        pil_img = Image.fromarray(test_img)
        
        # Convert to bytes
        buf = io.BytesIO()
        pil_img.save(buf, format='PNG')
        img_bytes = buf.getvalue()
        
        print(f"\n🧪 Testing with random image: {len(img_bytes)} bytes")
        
        # Test preprocessing
        processed = preprocess_image(img_bytes)
        print(f"✅ Preprocessed shape: {processed.shape}")
        
        # Test prediction
        pred = model.predict(processed, verbose=0)
        print(f"✅ Prediction shape: {pred.shape}")
        print(f"✅ Predicted class: {np.argmax(pred[0])}")
        
        # Test GradCAM
        print(f"\n🎯 Testing GradCAM generation...")
        gradcam_result = generate_gradcam(processed, 0)
        
        if gradcam_result:
            print(f"✅ GradCAM SUCCESS!")
            print(f"   Length: {len(gradcam_result)}")
            print(f"   Starts with: {gradcam_result[:50]}...")
            print(f"   Is data URL: {gradcam_result.startswith('data:image/')}")
        else:
            print(f"❌ GradCAM FAILED - returned None")
            
        return gradcam_result is not None
        
    except Exception as e:
        print(f"❌ Debug failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = debug_gradcam()
    print(f"\n{'✅ SUCCESS' if success else '❌ FAILED'}")
