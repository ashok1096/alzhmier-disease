# Alzheimer's Disease Classification Web Application

A full-stack web application for classifying Alzheimer's disease stages using deep learning and GradCAM visualization.

## 🚀 Quick Start

### Option 1: Start Both Servers (Recommended)
```bash
# Double-click or run from command line
start_both.bat
```

### Option 2: Start Servers Separately

**Backend Server:**
```bash
start_backend.bat
```

**Frontend Server (in a new terminal):**
```bash
start_frontend.bat
```

## 📋 Prerequisites

- **Python 3.8+** with pip
- **Node.js 16+** with npm
- **Git** (for cloning)

## 🔧 Manual Setup (if scripts don't work)

### Backend Setup

1. **Navigate to project root:**
   ```bash
   cd Alzheimer-Stages-Classification-using-Deep-Learning-main
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install fastapi uvicorn python-multipart pillow opencv-python tensorflow pydicom
   ```

4. **Start backend:**
   ```bash
   cd webapp\backend
   python main.py
   ```

### Frontend Setup

1. **Navigate to frontend directory:**
   ```bash
   cd webapp\frontend
   ```

2. **Install dependencies:**
   ```bash
   npm install
   ```

3. **Start development server:**
   ```bash
   npm run dev
   ```

## 🌐 Access URLs

- **Frontend:** http://localhost:5173
- **Backend API:** http://127.0.0.1:8080
- **API Documentation:** http://127.0.0.1:8080/docs

## 🧠 Features

- **File Upload:** Drag & drop or click to upload brain scan images
- **Multi-format Support:** JPEG, PNG, and DICOM files
- **Real-time Classification:** Instant analysis of uploaded images
- **GradCAM Visualization:** Visual explanation of model decisions
- **Responsive Design:** Works on desktop and mobile devices
- **Dark Mode:** Toggle between light and dark themes

## 📊 Supported Classifications

- **CN:** Cognitively Normal
- **EMCI:** Early Mild Cognitive Impairment
- **LMCI:** Late Mild Cognitive Impairment
- **AD:** Alzheimer's Disease

## 🔍 API Endpoints

- `GET /ping` - Health check
- `POST /predict` - Image classification
- `GET /model-details` - Model performance metrics
- `GET /docs` - Interactive API documentation

## 🛠️ Troubleshooting

### Backend Issues

1. **Model not found:**
   - Ensure the trained model file exists in the specified path
   - Check `params.yaml` configuration

2. **Import errors:**
   - Activate virtual environment: `venv\Scripts\activate`
   - Install missing packages: `pip install <package_name>`

3. **Port already in use:**
   - Change port in `main.py`: `uvicorn.run(app, host='0.0.0.0', port=8081)`

### Frontend Issues

1. **npm install fails:**
   - Delete `node_modules` and `package-lock.json`
   - Run `npm install` again

2. **CORS errors:**
   - Ensure backend is running on http://127.0.0.1:8080
   - Check browser console for specific errors

3. **API connection fails:**
   - Verify backend is running and accessible
   - Check `VITE_BACKEND_URL` environment variable

## 🧪 Testing

### Test Backend API:
```bash
# Test health check
curl http://127.0.0.1:8080/ping

# Test file upload (with a sample image)
curl -X POST "http://127.0.0.1:8080/predict" -F "file=@sample_image.jpg"
```

### Test Frontend:
1. Open http://localhost:5173
2. Upload a brain scan image
3. Verify classification results and GradCAM visualization

## 📁 Project Structure

```
webapp/
├── backend/
│   ├── main.py              # FastAPI server
│   ├── predictor.py         # ML model and GradCAM
│   └── model_metrics.json   # Model performance data
├── frontend/
│   ├── src/
│   │   ├── components/      # React components
│   │   ├── pages/          # Page components
│   │   ├── services/       # API services
│   │   └── contexts/       # React contexts
│   ├── package.json        # Dependencies
│   └── vite.config.js      # Vite configuration
└── README.md
```

## 🔒 Security Notes

- This is a demonstration application
- Do not use for actual medical diagnosis
- Always consult healthcare professionals for medical decisions
- Ensure proper data privacy when handling medical images

## 📝 Development

### Adding New Features:
1. Backend: Modify `main.py` or `predictor.py`
2. Frontend: Add components in `src/components/`
3. API: Update `api.js` service layer

### Environment Variables:
- `VITE_BACKEND_URL`: Frontend API endpoint (default: http://127.0.0.1:8080)

## 🤝 Support

If you encounter issues:
1. Check the console logs in both frontend and backend
2. Verify all dependencies are installed
3. Ensure ports 5173 and 8080 are available
4. Check firewall settings if needed

---

**Note:** This application is for educational and demonstration purposes only. It should not be used for actual medical diagnosis or treatment decisions.
