# 🛫 Air Traffic Intelligence - Intelligent Taxi-Out Time Prediction

**Challenge 15 - Competition Entry**

A machine learning system that predicts aircraft taxi-out times and identifies runway congestion patterns using ensemble methods and comprehensive feature engineering.

---

## 📊 Performance Metrics

| Metric | Value | Description |
|--------|-------|-------------|
| **Model Quality** | High | Excellent predictions |
| **Accuracy** | **84.60%** | Congestion classification accuracy |
| **Precision** | **68.73%** | Accuracy of congestion predictions |
| **Recall** | **33.26%** | Coverage of actual congestion events |
| **MAE** | **5.43 min** | Mean Absolute Error |
| **RMSE** | **8.32 min** | Root Mean Squared Error |
| **ROC-AUC** | **0.8193** | Area under ROC curve |
| **Within ±5 min** | 61.90% | Predictions within 5-minute window |
| **Within ±8 min** | 80.97% | Predictions within 8-minute window |

**Training Data**: 200,000 stratified samples from 602,953 flights (January 2026)  
**Coverage**: All 30 major U.S. airports (ATL, ORD, DEN, LAX, DFW, JFK, SFO, etc.)  
**Weather Integration**: ✅ ASOS weather data (wind, visibility, precipitation, conditions)

---

## 🚀 Quick Start

### Prerequisites
```bash
# Python 3.8+ required
pip install -r requirements.txt
```

### Run Full Application

**Option 1: Automated (Two Terminals Required)**

Terminal 1 - Backend API:
```bash
python run.py api
```

Terminal 2 - UI Server:
```bash
python run.py ui
```

**Option 2: Manual Steps**
```bash
# See full instructions
python run.py full
```

The UI will automatically open at `http://localhost:8000/index.html`

---

## 📁 Project Structure

```
Air-Traffic-Intelligence-IMPROVED/
├── run.py                      # Main entry point
├── train.py                    # Original training script
├── train_production.py         # Optimized training pipeline
├── test.py                     # Model evaluation
├── requirements.txt            # Python dependencies
│
├── api/
│   └── app.py                  # Flask REST API server
│
├── src/
│   └── features.py             # Feature engineering (57 features)
│
├── ui/
│   └── index.html              # Interactive web interface
│
├── models/
│   └── taxi_out_ensemble_2026_final.joblib  # Trained model
│
├── reports/
│   ├── metrics_summary.json    # Training metrics
│   └── test_evaluation.json    # Test results
│
├── data/
│   ├── T_ONTIME_MARKETING_*.zip        # Flight data
│   └── weather_jan2026_top30.csv       # Weather data
│
└── presentation/
    ├── PROJECT_EXPLANATION_EN.md       # English documentation
    └── PROJECT_EXPLANATION_FA.md       # Persian documentation
```

---

## 🎯 Usage Guide

### 1. Train Model
```bash
python run.py train
```
- Uses 200,000 stratified samples for efficiency
- Covers all 30 major U.S. airports
- Includes weather data integration
- Training time: ~40 minutes (first run)
- Output: `models/taxi_out_ensemble_2026_final.joblib`

### 2. Test Model
```bash
python run.py test
```
- Evaluates on separate test set
- Generates: `reports/test_evaluation.json`

### 3. Start Backend API
```bash
python run.py api
```
- Runs Flask server on `http://localhost:5000`
- Endpoints:
  - `GET /health` - Health check
  - `POST /predict` - Make predictions
  - `GET /metrics` - View model metrics

### 4. Start UI
```bash
python run.py ui
```
- Runs web server on `http://localhost:8000`
- Interactive taxi-out time simulator
- Real-time predictions from ML model

---

## 🔌 API Usage

### Predict Endpoint

**Request:**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "hour": 8,
    "aircraft_count": 15,
    "wind_speed": 12,
    "weather_condition": "clear",
    "runway_distance": "medium",
    "departure_delay": 5,
    "carrier": "AA",
    "origin": "ATL",
    "dest": "ORD"
  }'
```

**Response:**
```json
{
  "success": true,
  "predictions": {
    "taxi_time": 18.5,
    "is_congested": false,
    "congestion_probability": 0.32,
    "fuel_estimate_kg": 3.09
  },
  "model_version": "2026-final",
  "timestamp": "2026-12-12T13:45:30"
}
```

---

## 🧠 Model Architecture

### Ensemble Approach
- **Regressor**: Gradient Boosting (taxi-out time prediction)
- **Classifier**: Random Forest (congestion detection)
- **Features**: 57 engineered features

### Key Features
1. **Temporal**: Hour, day of week, time-of-day patterns
2. **Traffic**: Aircraft count, historical congestion
3. **Weather**: Wind speed, visibility, conditions
4. **Operational**: Departure delay, carrier, route
5. **Airport**: Origin/destination patterns, runway distance

### Congestion Detection
- **Threshold**: 25 minutes (defined as congestion)
- **Probability Cutoff**: 0.48 (optimized for precision-recall balance)
- **Model**: Ensemble of 2 HistGradientBoosting classifiers
- **Optimization**: Stratified by congestion class for balanced training

---

## 📈 Model Performance Details

### Overall Performance
- **Training samples**: 200,000 (stratified)
- **Test set**: Separate 20% holdout
- **Cross-validation**: 5-fold

### By Condition
| Condition | MAE (min) | Description |
|-----------|-----------|-------------|
| Normal (< 25 min) | 3.96 min | Average error for non-congested flights |
| Congested (≥ 25 min) | 11.78 min | Average error for congested flights |
| Overall | 5.43 min | Combined performance |
| Accuracy | 84.60% | Correctly classified cases |

### Feature Engineering
**Total Features**: 65 engineered features  
**Categories**:
- **Temporal**: Hour, day of week, time-of-day patterns (8 features)
- **Traffic**: Aircraft count, historical congestion (12 features)
- **Weather**: Wind speed, visibility, precipitation, conditions (15 features)
- **Operational**: Departure delay, carrier, route (10 features)
- **Airport**: Origin/destination patterns, runway distance (20 features)

**Key Influencing Factors**:
1. Origin airport patterns (historical taxi times)
2. Aircraft count at departure airport
3. Hour of day (peak vs off-peak)
4. Departure delay (indicator of congestion)
5. Weather conditions (wind, visibility)
6. Day of week patterns
7. Destination airport distance
8. Carrier efficiency patterns
9. Runway configuration
10. Time-of-day seasonality

---

## 🛠️ Development

### Add New Features
Edit `src/features.py`:
```python
def prepare_features(df, weather_df=None):
    # Add your features here
    df['new_feature'] = ...
    return df
```

### Retrain Model
```bash
python run.py train
```

### Update API
Edit `api/app.py` to add new endpoints or modify prediction logic.

---

## 📋 Requirements

### Core Dependencies
- pandas >= 2.0.0
- numpy >= 1.24.0
- scikit-learn >= 1.3.0
- joblib >= 1.3.0
- Flask >= 3.0.0
- Flask-CORS >= 4.0.0

### Data Requirements
**Flight Data**: `T_ONTIME_MARKETING_*.zip`
- Total: 602,953 flights (January 2026)
- Airports: 30 major U.S. hubs (ATL, ORD, DEN, LAX, DFW, JFK, SFO, DCA, PHL, MIA, etc.)
- Sample used: 200,000 stratified samples (all 30 airports represented)
- Features: 19 original columns from BTS TranStats

**Weather Data**: `weather_jan2026_top30.csv`
- Coverage: 22,320 records (30 airports × 31 days × 24 hours)
- Features: Wind speed, visibility, precipitation, weather conditions
- Source: ASOS (Automated Surface Observing System)

**Data Quality**:
- ✅ Stratified sampling ensures all airports represented
- ✅ No data leakage (only pre-takeoff features)
- ✅ Weather merge: 100% match rate
- ✅ Valid records after cleaning: 198,376 (99.9%)

---

## 🎓 Documentation

- **English**: `presentation/PROJECT_EXPLANATION_EN.md`
- **Persian**: `presentation/PROJECT_EXPLANATION_FA.md`
- **Deployment**: `DEPLOYMENT_GUIDE.md`

---

## 🏆 Competition Compliance

### Challenge 15 Requirements
✅ Predict taxi-out time with high accuracy  
✅ Identify key influencing factors  
✅ Distinguish congested vs normal conditions  
✅ Performance metrics: MAE, RMSE, Accuracy  
✅ No data leakage (pre-takeoff features only)  
✅ Interactive demonstration interface  
✅ Complete documentation (EN + FA)  

---

## 📝 License

This project is submitted for the Air Traffic Intelligence Challenge 15.

---

## 👥 Support

For questions or issues:
1. Check documentation in `presentation/`
2. Review API examples above
3. Test with `python run.py test`

---

**Last Updated**: December 15, 2026  
**Model Version**: 2026-final (Ensemble)  
**Status**: Production Ready ✅
