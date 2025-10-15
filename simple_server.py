#!/usr/bin/env python3
"""
Simplified FastAPI server for Alzheimer's classification
"""
import os
import sys
import io
import base64
import json
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# Set TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
import uvicorn

# Import ML dependencies
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
import cv2

# Load configuration
try:
    from src.get_data import read_params
    config = read_params("params.yaml")
    model_path = config['model']['sav_dir']
    class_names = list(config['raw_data']['classes'])
    print(f"Config loaded. Model path: {model_path}")
except Exception as e:
    print(f"Error loading config: {e}")
    model_path = "models/trained.h5"
    class_names = ['AD', 'CN', 'EMCI', 'LMCI']

# Load model
print("Loading model...")
try:
    model = load_model(model_path)
    print(f"Model loaded successfully. Input shape: {model.input_shape}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# Create FastAPI app
app = FastAPI(title="Alzheimer's Classification API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

def preprocess_image(image_bytes):
    """Preprocess image for model prediction"""
    try:
        print(f"Processing image, size: {len(image_bytes)} bytes")
        
        # Open image
        image = Image.open(io.BytesIO(image_bytes))
        print(f"Image opened: {image.size}, mode: {image.mode}")
        
        # Convert to RGB
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize to model input size
        image = image.resize((224, 224))
        
        # Convert to array and normalize
        image_array = np.array(image, dtype=np.float32) / 255.0
        image_array = np.expand_dims(image_array, axis=0)
        
        print(f"Image preprocessed: {image_array.shape}")
        return image_array
        
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        raise

def simple_gradcam(img_array, class_index):
    """Simple Grad-CAM implementation"""
    try:
        if model is None:
            return None
            
        # Find last conv layer
        last_conv_layer = None
        for layer in reversed(model.layers):
            if len(layer.output.shape) == 4:
                last_conv_layer = layer
                break
        
        if last_conv_layer is None:
            print("No conv layer found for Grad-CAM")
            return None
        
        # Create gradient model
        grad_model = tf.keras.models.Model(
            inputs=[model.inputs], 
            outputs=[last_conv_layer.output, model.output]
        )
        
        # Compute gradients
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            loss = predictions[:, class_index]
        
        grads = tape.gradient(loss, conv_outputs)
        if grads is None:
            return None
        
        # Pool gradients and compute CAM
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        
        # Weight feature maps
        for i in range(pooled_grads.shape[-1]):
            conv_outputs = conv_outputs[:, :, i] * pooled_grads[i]
        
        # Create heatmap
        heatmap = tf.reduce_mean(conv_outputs, axis=-1)
        heatmap = tf.maximum(heatmap, 0) / tf.reduce_max(heatmap)
        heatmap = heatmap.numpy()
        
        # Resize and apply colormap
        heatmap = cv2.resize(heatmap, (224, 224))
        heatmap = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        
        # Superimpose on original image
        img = np.uint8(img_array[0] * 255)
        superimposed = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
        
        # Encode to base64
        pil_img = Image.fromarray(superimposed)
        buf = io.BytesIO()
        pil_img.save(buf, format='PNG')
        encoded = base64.b64encode(buf.getvalue()).decode('utf-8')
        
        return encoded
        
    except Exception as e:
        print(f"Grad-CAM error: {e}")
        return None

@app.get("/")
def root():
    return RedirectResponse(url="/docs")

@app.get("/ping")
def ping():
    return {"message": "Server is running", "model_loaded": model is not None}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Predict Alzheimer's stage from brain scan"""
    try:
        print(f"Received file: {file.filename}, type: {file.content_type}")
        
        if model is None:
            return JSONResponse(
                status_code=500, 
                content={"error": "Model not loaded"}
            )
        
        # Read image
        image_bytes = await file.read()
        print(f"File read: {len(image_bytes)} bytes")
        
        # Preprocess
        image_array = preprocess_image(image_bytes)
        
        # Predict
        print("Making prediction...")
        predictions = model.predict(image_array, verbose=0)[0]
        predicted_idx = np.argmax(predictions)
        confidence = float(np.max(predictions) * 100)
        
        # Get class names
        short_class = class_names[predicted_idx]
        label_map = {
            "AD": "Alzheimer's Disease",
            "CN": "Cognitively Normal", 
            "EMCI": "Early Mild Cognitive Impairment",
            "LMCI": "Late Mild Cognitive Impairment"
        }
        full_class = label_map.get(short_class, short_class)
        
        # Generate Grad-CAM
        print("Generating Grad-CAM...")
        gradcam = simple_gradcam(image_array, predicted_idx)
        
        result = {
            "predicted_class": full_class,
            "class_code": short_class,
            "confidence": round(confidence, 2),
            "gradcam": gradcam
        }
        
        print(f"Prediction complete: {short_class} ({confidence:.1f}%)")
        return result
        
    except Exception as e:
        print(f"Prediction error: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"error": f"Prediction failed: {str(e)}"}
        )

@app.get("/model-details")
def model_details():
    """Get model information"""
    if model is None:
        return JSONResponse(
            status_code=404,
            content={"error": "Model not loaded"}
        )
    
    return {
        "model_loaded": True,
        "input_shape": model.input_shape,
        "output_shape": model.output_shape,
        "classes": class_names
    }

if __name__ == "__main__":
    print("Starting Alzheimer's Classification Server...")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
