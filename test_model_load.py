#!/usr/bin/env python3
"""
Simple test script to verify model loading and basic functionality
"""
import os
import sys
sys.path.append(os.path.abspath('.'))

print("🔍 Testing model loading...")

try:
    # Test basic imports
    print("✅ Testing imports...")
    import tensorflow as tf
    print(f"✅ TensorFlow version: {tf.__version__}")
    
    # Test params loading
    from src.get_data import read_params
    params_path = "params.yaml"
    config = read_params(params_path)
    print("✅ Config loaded successfully")
    
    # Test model loading
    model_path = config['model']['sav_dir']
    print(f"🔍 Loading model from: {model_path}")
    
    if os.path.exists(model_path):
        model = tf.keras.models.load_model(model_path)
        print("✅ Model loaded successfully!")
        print(f"✅ Model input shape: {model.input.shape}")
        print(f"✅ Model output shape: {model.output.shape}")
        
        # Test prediction with dummy data
        import numpy as np
        dummy_input = np.random.random((1, 224, 224, 3))
        prediction = model.predict(dummy_input, verbose=0)
        print(f"✅ Test prediction shape: {prediction.shape}")
        print("✅ Model is working correctly!")
        
    else:
        print(f"❌ Model file not found at: {model_path}")
        
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()

print("🔍 Test complete.")
