# ✅ Project Setup Complete

## Backend Status: **RUNNING** ✓

The FastAPI backend is successfully running and ready to accept requests.

### 🔧 What Was Done

1. **Created Python virtual environment** (`.venv`)
2. **Installed all runtime dependencies** from `req_prod.txt`:
   - TensorFlow 2.16.1
   - FastAPI + Uvicorn
   - Keras, NumPy, Pandas, OpenCV, Matplotlib, etc.
3. **Fixed compatibility issue**: Updated `webapp/backend/predictor.py` to use `tensorflow.keras` instead of standalone `keras` for TensorFlow 2.16 compatibility
4. **Started Uvicorn server** on `http://127.0.0.1:8000`

### 🌐 Backend Access

- **API Base URL**: `http://127.0.0.1:8000`
- **Interactive Docs (Swagger UI)**: `http://127.0.0.1:8000/docs`
- **Health Check**: `http://127.0.0.1:8000/ping`
- **Prediction Endpoint**: `POST http://127.0.0.1:8000/predict` (upload MRI image)
- **Model Details**: `GET http://127.0.0.1:8000/model-details`

### ✅ Verified Working

- Server responds to `/ping` with: `"hello, mic check 1 2 3...."`
- Swagger docs are accessible
- Model file exists at `models/trained.h5` (100 MB)
- All dependencies installed successfully

### 📊 Model Information

- **Architecture**: VGG19 with custom classification layers
- **Classes**: AD, CN, EMCI, LMCI (4 Alzheimer's stages)
- **Input**: 224x224 RGB images
- **Features**: Grad-CAM visualization, confidence scores

---

## Frontend Status: **NOT STARTED** ⚠️

The frontend is a React + Vite app located in `webapp/frontend/`.

### 📋 Frontend Requirements

To run the frontend, you need:
- **Node.js** (v16 or higher recommended)
- **npm** (comes with Node.js)

### 🚀 Frontend Setup Steps (when Node.js is installed)

```powershell
# Navigate to frontend directory
cd webapp\frontend

# Install dependencies
npm install

# Start development server (usually runs on http://localhost:5173)
npm run dev
```

### 📥 Install Node.js

Download from: https://nodejs.org/
- Recommended: LTS version (Long Term Support)
- After installation, restart your terminal/IDE

---

## 🔄 Managing the Backend

### Stop the server
```powershell
# Find the uvicorn process
Get-Process | Where-Object {$_.ProcessName -like "*uvicorn*"}

# Stop it (replace PID with actual process ID)
Stop-Process -Id <PID>
```

### Restart the server
```powershell
cd "c:\Users\CARE\Downloads\Alzheimer-Stages-Classification-using-Deep-Learning-main"
.\.venv\Scripts\uvicorn webapp.backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### Activate virtual environment manually
```powershell
.\.venv\Scripts\Activate.ps1
```

---

## 🧪 Testing the API

### Using PowerShell (curl)
```powershell
# Health check
curl http://127.0.0.1:8000/ping

# Upload image for prediction (replace path)
curl -X POST http://127.0.0.1:8000/predict -F "file=@path\to\mri_image.jpg"
```

### Using Swagger UI
1. Open `http://127.0.0.1:8000/docs` in your browser
2. Click on `/predict` endpoint
3. Click "Try it out"
4. Upload an MRI image
5. Click "Execute"

---

## 📂 Project Structure

```
.
├── .venv/                  # Python virtual environment (created)
├── models/
│   └── trained.h5         # Pre-trained VGG19 model (100 MB) ✓
├── webapp/
│   ├── backend/           # FastAPI app (RUNNING) ✓
│   │   ├── main.py        # Server entry point
│   │   └── predictor.py   # ML inference logic (FIXED) ✓
│   └── frontend/          # React app (needs Node.js)
├── params.yaml            # Model configuration
├── req_prod.txt           # Runtime dependencies (installed) ✓
└── requirements.txt       # Full dev dependencies
```

---

## 🐛 Issues Fixed

1. **Keras Import Error**: Changed `from keras.models import load_model` to `from tensorflow.keras.models import load_model` in `webapp/backend/predictor.py` to ensure compatibility with TensorFlow 2.16.1

---

## 📝 Next Steps

1. **Install Node.js** if you want to run the frontend
2. **Test the API** using Swagger UI at `http://127.0.0.1:8000/docs`
3. **Upload MRI images** to get predictions with Grad-CAM visualizations

---

## 🆘 Troubleshooting

### Backend not responding?
```powershell
# Check if server is running
Get-Process | Where-Object {$_.ProcessName -like "*uvicorn*"}

# Check if port 8000 is in use
netstat -ano | findstr :8000
```

### Import errors?
```powershell
# Verify virtual environment is activated
.\.venv\Scripts\Activate.ps1

# Reinstall dependencies
pip install -r req_prod.txt
```

---

**Setup completed at**: 2025-10-06 20:38 IST
**Backend Server**: ✅ Running on http://127.0.0.1:8000
**Frontend**: ⏳ Awaiting Node.js installation
