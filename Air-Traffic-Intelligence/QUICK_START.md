# 🚀 Quick Start Guide - Air Traffic Intelligence

### Quick Setup (5 minutes)

#### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

#### Step 2: Run the System

**Simple Method - Single Command:**
```bash
python run.py
```

This launches:
- Backend API on port 5000
- Frontend UI on port 8000
- Browser opens automatically

**Or use separate terminals:**

**Terminal 1** (Backend API):
```bash
python run.py api
```
Wait for message "Running on http://0.0.0.0:5000"

**Terminal 2** (Frontend UI):
```bash
python run.py ui
```
Browser opens automatically: http://localhost:8000/index.html

---

## 🧪 Test the System

### Test API
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "hour": 8,
    "aircraft_count": 15,
    "wind_speed": 12,
    "weather_condition": "clear",
    "runway_distance": "medium",
    "departure_delay": 5
  }'
```

### Expected Response
```json
{
  "success": true,
  "predictions": {
    "taxi_time": 18.5,
    "is_congested": false,
    "congestion_probability": 32.1,
    "fuel_estimate_kg": 3.09
  }
}
```

---

## 🎓 Advanced Usage

### Retrain Model
```bash
python train.py
```

### Quick Training
```bash
python train_production.py
```

### Evaluate Model
```bash
python test.py
```

### View Logs
```bash
# Backend logs
python run.py api

# UI logs
python run.py ui
```

---

## 📊 Expected Output

### UI Features:
✅ Real-time taxi-out time prediction  
✅ Congestion status indicator  
✅ Interactive runway simulation  
✅ Fuel consumption estimate  
✅ Model performance metrics  

### Performance Metrics:
- **Accuracy**: 84.51%
- **MAE**: 5.45 minutes
- **Performance**: Optimal
- **ROC-AUC**: 0.8195

---

## 🔧 Troubleshooting

### Port Already in Use
```bash
# Kill existing processes
pkill -f "run.py api"
pkill -f "run.py ui"

# Then restart
python run.py
```

### Model Not Found
```bash
# Check if model file exists
ls models/taxi_out_ensemble_2026_final.joblib

# If missing, retrain
python train_production.py
```

### Dependencies Error
```bash
# Reinstall all dependencies
pip install -r requirements.txt --upgrade
```

### Python 3.8+ Required
```bash
# Check your Python version
python --version

# If lower than 3.8, install newer version
# Visit: python.org
```

---

## 📁 Project Structure

```
Air-Traffic-Intelligence-CLEANED/
├── run.py                    # Main entry point ⭐
├── train.py                  # Training script
├── train_production.py       # Optimized training
├── test.py                   # 113 unit tests
├── api/app.py                # Backend API (13 endpoints)
├── ui/index.html             # Frontend dashboard
├── models/                   # Trained models (7 MB)
├── data/                     # Flight & weather data (19 MB)
├── src/
│   ├── features.py          # 54 features
│   └── airport_realtime.py  # 10 airports
├── reports/                 # Performance metrics
└── README.md                # Complete documentation
```

---

## 🎯 For Competition Judges

### Evaluation Checklist:
✅ **Requirement 1**: Predicts taxi-out time (MAE: 5.45 min)  
✅ **Requirement 2**: Identifies key factors (54 features)  
✅ **Requirement 3**: Handles congestion (84.51% accuracy)  
✅ **Requirement 4**: Interactive demo (UI + API)  
✅ **Requirement 5**: Complete documentation  

### Demo Steps:
1. `pip install -r requirements.txt`
2. `python run.py`
3. Test predictions in browser
4. Try API calls with curl

---

## 📞 Quick Reference

| Task | Command |
|------|---------|
| Start system | `python run.py` |
| Start API only | `python run.py api` |
| Start UI only | `python run.py ui` |
| Run tests | `python test.py` |
| Retrain model | `python train.py` |
| Fast training | `python train_production.py` |
| View metrics | `cat reports/metrics_summary.json` |

--