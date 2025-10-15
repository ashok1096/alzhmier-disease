#!/usr/bin/env python3
"""
Model inspection script to understand architecture for Grad-CAM debugging
"""
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), './')))

def inspect_model():
    """Inspect the loaded model architecture"""
    try:
        from src.get_data import read_params
        from tensorflow.keras.models import load_model
        
        # Load configuration
        params_path = "params.yaml"
        config = read_params(params_path)
        model_path = config['model']['sav_dir']
        
        print(f"🔍 Loading model from: {model_path}")
        model = load_model(model_path)
        
        print(f"\n📊 Model Summary:")
        print("=" * 50)
        model.summary()
        
        print(f"\n🏗️ Layer Analysis:")
        print("=" * 50)
        
        conv_layers = []
        for i, layer in enumerate(model.layers):
            layer_type = layer.__class__.__name__
            try:
                output_shape = layer.output.shape
                is_4d = len(output_shape) == 4
                
                print(f"{i:2d}. {layer.name:20s} | {layer_type:15s} | {str(output_shape):20s} | {'✅ 4D' if is_4d else ''}")
                
                if is_4d:
                    conv_layers.append((i, layer.name, layer_type, output_shape))
                    
            except Exception as e:
                print(f"{i:2d}. {layer.name:20s} | {layer_type:15s} | Error: {e}")
        
        print(f"\n🎯 Suitable Layers for Grad-CAM:")
        print("=" * 50)
        
        if conv_layers:
            print("Found 4D layers (suitable for Grad-CAM):")
            for idx, name, layer_type, shape in conv_layers:
                print(f"  {idx:2d}. {name} ({layer_type}) - {shape}")
            
            last_conv = conv_layers[-1]
            print(f"\n🎯 Auto-selected layer: {last_conv[1]} (index {last_conv[0]})")
        else:
            print("❌ No 4D convolutional layers found!")
            print("This model may not be suitable for Grad-CAM visualization.")
        
        # Test a forward pass
        print(f"\n🧪 Testing Forward Pass:")
        print("=" * 50)
        
        import numpy as np
        test_input = np.random.random((1, 224, 224, 3)).astype(np.float32)
        
        try:
            predictions = model.predict(test_input, verbose=0)
            print(f"✅ Forward pass successful")
            print(f"   Input shape: {test_input.shape}")
            print(f"   Output shape: {predictions.shape}")
            print(f"   Output classes: {predictions.shape[-1]}")
            
            # Show class probabilities
            probs = predictions[0]
            print(f"   Sample predictions: {probs[:5]}...")  # First 5 classes
            
        except Exception as e:
            print(f"❌ Forward pass failed: {e}")
        
        return model, conv_layers
        
    except Exception as e:
        print(f"❌ Model inspection failed: {e}")
        import traceback
        traceback.print_exc()
        return None, []

def test_gradcam_on_specific_layer(model, layer_name):
    """Test Grad-CAM generation on a specific layer"""
    print(f"\n🎯 Testing Grad-CAM on layer: {layer_name}")
    print("=" * 50)
    
    try:
        import tensorflow as tf
        import numpy as np
        
        # Find the target layer
        target_layer = None
        for layer in model.layers:
            if layer.name == layer_name:
                target_layer = layer
                break
        
        if target_layer is None:
            print(f"❌ Layer '{layer_name}' not found")
            return False
        
        print(f"✅ Found target layer: {target_layer.name}")
        print(f"   Type: {target_layer.__class__.__name__}")
        print(f"   Output shape: {target_layer.output.shape}")
        
        # Create gradient model
        grad_model = tf.keras.models.Model(
            [model.inputs], [target_layer.output, model.output]
        )
        
        # Test input
        test_input = np.random.random((1, 224, 224, 3)).astype(np.float32)
        
        # Compute gradients
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(test_input, training=False)
            loss = predictions[:, 0]  # Use first class
        
        grads = tape.gradient(loss, conv_outputs)
        
        if grads is not None:
            print(f"✅ Gradients computed successfully")
            print(f"   Conv outputs shape: {conv_outputs.shape}")
            print(f"   Gradients shape: {grads.shape}")
            
            # Compute CAM
            weights = tf.reduce_mean(grads, axis=(0, 1))
            cam = tf.reduce_sum(conv_outputs * weights, axis=-1)
            
            print(f"   CAM shape: {cam.shape}")
            print(f"   CAM min/max: {tf.reduce_min(cam).numpy():.4f} / {tf.reduce_max(cam).numpy():.4f}")
            
            return True
        else:
            print(f"❌ Gradients are None")
            return False
            
    except Exception as e:
        print(f"❌ Grad-CAM test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("🔬 Model Architecture Inspector for Grad-CAM")
    print("=" * 60)
    
    model, conv_layers = inspect_model()
    
    if model and conv_layers:
        # Test Grad-CAM on the last convolutional layer
        last_conv_name = conv_layers[-1][1]
        test_gradcam_on_specific_layer(model, last_conv_name)
        
        print(f"\n💡 Recommendations:")
        print("=" * 30)
        print(f"✅ Model loaded successfully")
        print(f"✅ Found {len(conv_layers)} suitable layers for Grad-CAM")
        print(f"✅ Recommended layer: {last_conv_name}")
        
    else:
        print(f"\n❌ Issues Found:")
        print("=" * 20)
        print("- Model could not be loaded or has no convolutional layers")
        print("- Check params.yaml and model file path")
        print("- Verify model architecture is suitable for Grad-CAM")

if __name__ == "__main__":
    main()
