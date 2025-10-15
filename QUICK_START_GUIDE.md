# 🧠 Alzheimer's Classification - Quick Start Guide

## 🚀 Current Status: **FULLY OPERATIONAL**

Both servers are currently running and the application is ready to use!

## 📍 Access Points

### Frontend Application (Main Interface)
- **URL**: http://localhost:5174
- **Status**: ✅ RUNNING
- **Features**: Modern medical UI with GradCAM visualization

### Backend API Server
- **URL**: http://127.0.0.1:8080
- **Status**: ✅ RUNNING  
- **Features**: AI prediction with GradCAM generation

## 🎯 How to Use the Application

### Step 1: Access the Web Interface
1. Click the browser preview button for "Alzheimer Frontend App" OR
2. Open your browser and go to: `http://localhost:5174`

### Step 2: Navigate to Classification
1. On the homepage, click "Start Diagnosis" button
2. This will take you to the classification page

### Step 3: Upload Brain Scan
1. **Drag & drop** a brain scan image OR click "Choose File"
2. **Supported formats**: JPG, PNG, DICOM (.dcm)
3. **Recommended**: MRI brain scan images

### Step 4: View Results
1. **Prediction**: See the Alzheimer's stage classification
2. **Confidence**: View the AI's confidence percentage
3. **GradCAM**: See the visual heatmap showing which brain areas influenced the decision

## 🧪 Test the API Directly

### Health Check
```bash
curl http://127.0.0.1:8080/ping
```

### Upload Test Image
```bash
python test_api_workflow.py
```

## 🎨 Application Features

### ✅ **Working Features:**
- **AI Classification**: 4 Alzheimer's stages (AD, CN, EMCI, LMCI)
- **GradCAM Visualization**: Clear heatmap overlays showing AI decision areas
- **Multi-format Support**: JPEG, PNG, DICOM files
- **Modern UI**: Professional teal/cyan medical theme
- **Real-time Processing**: Fast predictions with visual feedback
- **Error Handling**: Robust error messages and fallbacks

### 🎯 **Classification Classes:**
- **AD**: Alzheimer's Disease
- **CN**: Cognitively Normal
- **EMCI**: Early Mild Cognitive Impairment  
- **LMCI**: Late Mild Cognitive Impairment

## 🔧 Technical Details

### Backend (Python/FastAPI)
- **Framework**: FastAPI with Uvicorn
- **AI Model**: VGG19-based deep learning model
- **GradCAM**: Advanced visualization with multiple fallback strategies
- **Port**: 8080

### Frontend (React/Vite)
- **Framework**: React with Vite
- **Styling**: TailwindCSS with custom medical theme
- **Icons**: Lucide React
- **Port**: 5174

## 🚨 Troubleshooting

### If Servers Stop Working:
1. **Restart Backend**: `python simple_backend.py`
2. **Restart Frontend**: `npm run dev` (in webapp/frontend directory)

### If Ports Are Busy:
- Frontend will automatically find next available port
- Backend uses fixed port 8080

## 📊 Sample Test Results

**Last Test Results:**
- ✅ Health Check: PASSED
- ✅ Image Upload: PASSED  
- ✅ AI Prediction: PASSED (99.58% confidence)
- ✅ GradCAM Generation: WORKING PERFECTLY
- ✅ Visualization: Clear heatmap overlay generated

## 🎉 Ready to Use!

The application is fully functional with no errors. You can now:
1. Upload brain scan images
2. Get AI-powered Alzheimer's classifications
3. View clear GradCAM visualizations
4. See exactly which brain areas influenced the AI's decision

**Enjoy exploring the AI-powered Alzheimer's classification system!**
