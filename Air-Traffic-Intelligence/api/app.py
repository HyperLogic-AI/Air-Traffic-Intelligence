"""
Flask API for Air Traffic Intelligence - Taxi-Out Time Prediction
Provides real-time prediction endpoint for the UI
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
from src.features import prepare_features
from src.airport_realtime import RealTimeAirportData

app = Flask(__name__)
CORS(app)  # Enable CORS for UI connection

# Load trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'taxi_out_ensemble_2026_final.joblib')
model_data = None

# Initialize airport data
airport_data = RealTimeAirportData()

def load_model():
    global model_data
    if model_data is None:
        print(f"Loading model from {MODEL_PATH}...")
        model_data = joblib.load(MODEL_PATH)
        print(f"✓ Model loaded successfully")
    return model_data

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_data is not None
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict taxi-out time and congestion probability
    
    Expected JSON body:
    {
        "hour": 8,
        "aircraft_count": 5,
        "wind_speed": 10,
        "weather_condition": "clear",  # clear, cloudy, rain, storm
        "runway_distance": "standard",  # short, standard, far
        "departure_delay": 0,
        "carrier": "AA",  # optional
        "origin": "ATL",  # optional
        "dest": "ORD"     # optional
    }
    """
    try:
        data = request.json
        
        # Load model if not loaded
        models = load_model()
        reg_model = models['regressor']
        clf_model = models['classifier']
        feature_names = models['feature_names']
        threshold = models['threshold']
        
        # Create input dataframe
        input_data = {
            'CRS_DEP_TIME': data.get('hour', 8) * 100,  # Convert to HHMM format
            'queue_15min': data.get('aircraft_count', 5),
            'queue_30min': data.get('aircraft_count', 5) * 1.8,
            'queue_60min': data.get('aircraft_count', 5) * 3.2,
            'queue_90min': data.get('aircraft_count', 5) * 4.5,
            'DEP_DELAY': data.get('departure_delay', 0),
            'wind_speed': data.get('wind_speed', 10),
            'OP_UNIQUE_CARRIER': data.get('carrier', 'AA'),
            'ORIGIN': data.get('origin', 'ATL'),
            'DEST': data.get('dest', 'ORD'),
            'DAY_OF_WEEK': 1,  # Default Monday
            'DISTANCE': 1000 if data.get('runway_distance') == 'far' else 500 if data.get('runway_distance') == 'short' else 750,
        }
        
        # Add weather condition encoding
        weather = data.get('weather_condition', 'clear')
        input_data['weather_clear'] = 1 if weather == 'clear' else 0
        input_data['weather_cloudy'] = 1 if weather == 'cloudy' else 0
        input_data['weather_rain'] = 1 if weather == 'rain' else 0
        input_data['weather_storm'] = 1 if weather == 'storm' else 0
        
        df = pd.DataFrame([input_data])
        
        # Prepare features (use same pipeline as training)
        # For simplicity, we'll create basic features here
        # In production, you'd want to use the full feature engineering pipeline
        
        # Create hour features
        df['hour'] = df['CRS_DEP_TIME'] // 100
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['is_rush_hour'] = ((df['hour'] >= 7) & (df['hour'] <= 9)) | ((df['hour'] >= 17) & (df['hour'] <= 19))
        
        # Queue ratios
        df['queue_ratio_30_15'] = df['queue_30min'] / (df['queue_15min'] + 1)
        df['queue_ratio_60_30'] = df['queue_60min'] / (df['queue_30min'] + 1)
        
        # Interaction features
        df['queue_delay_interaction'] = df['queue_15min'] * np.log1p(df['DEP_DELAY'])
        df['wind_queue_interaction'] = df['wind_speed'] * df['queue_15min']
        
        # Ensure all required features exist (fill missing with 0)
        for feat in feature_names:
            if feat not in df.columns:
                df[feat] = 0
        
        # Add target-encoded features using maps from model
        global_mean = models.get('global_mean', 15.0)
        
        # Map origin/dest to target-encoded means
        # (In production, these would come from actual origin/dest airport IDs)
        if 'ORIGIN_AIRPORT_ID' not in df.columns:
            df['ORIGIN_AIRPORT_ID'] = 10001  # Placeholder ATL
        if 'DEST_AIRPORT_ID' not in df.columns:
            df['DEST_AIRPORT_ID'] = 10002    # Placeholder ORD
        
        df['origin_oof_mean'] = df['ORIGIN_AIRPORT_ID'].map(
            models['origin_map']
        ).fillna(global_mean)
        
        df['dest_oof_mean'] = df['DEST_AIRPORT_ID'].map(
            models['dest_map']
        ).fillna(global_mean)
        
        # Create origin_hour_code if needed
        if 'origin_hour_code' not in df.columns:
            df['origin_hour_code'] = df['ORIGIN_AIRPORT_ID'] * 100 + df['hour']
        
        df['origin_hour_oof_mean'] = df['origin_hour_code'].map(
            models['origin_hour_map']
        ).fillna(global_mean)
        
        # Select only the features used during training
        X = df[feature_names]
        
        # Make predictions
        taxi_time = float(reg_model.predict(X)[0])
        congestion_prob = float(clf_model.predict_proba(X)[0][1]) * 100  # Probability of congested class
        
        # Determine status
        is_congested = taxi_time >= threshold
        
        # Calculate fuel estimate (approximate)
        fuel_kg = taxi_time * 0.167  # kg per minute
        
        return jsonify({
            'success': True,
            'predictions': {
                'taxi_time': round(taxi_time, 1),
                'congestion_probability': round(congestion_prob, 1),
                'is_congested': is_congested,
                'fuel_estimate_kg': round(fuel_kg, 1),
                'status': 'Congested' if is_congested else 'Normal Flow'
            },
            'inputs': data
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/metrics', methods=['GET'])
def metrics():
    """Return model performance metrics"""
    try:
        import json
        metrics_path = os.path.join(os.path.dirname(__file__), '..', 'reports', 'metrics_summary.json')
        with open(metrics_path, 'r') as f:
            metrics_data = json.load(f)
        return jsonify({
            'success': True,
            'metrics': metrics_data
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

# ============ REAL-TIME AIRPORT DATA ENDPOINTS ============

@app.route('/airport/<code>', methods=['GET'])
def get_airport_info(code):
    """
    Get airport information with weather and congestion data
    
    Args:
        code: Airport IATA code (e.g., ATL, ORD, DFW)
    
    Returns:
        Airport info, weather, and congestion assessment
    """
    try:
        aircraft_count = request.args.get('aircraft_count', type=int)
        summary = airport_data.get_airport_summary(code.upper(), aircraft_count)
        
        return jsonify({
            'success': True,
            'data': summary
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/airports', methods=['GET'])
def compare_airports():
    """
    Compare multiple airports by congestion risk
    
    Query params:
        codes: Comma-separated airport codes (e.g., ATL,ORD,DFW,DEN,LAX)
    
    Returns:
        List of airports sorted by congestion risk
    """
    try:
        codes_param = request.args.get('codes', 'ATL,ORD,DFW,DEN,LAX')
        codes = [c.strip().upper() for c in codes_param.split(',')]
        
        summaries = airport_data.compare_airports(codes)
        
        return jsonify({
            'success': True,
            'airports': summaries,
            'timestamp': pd.Timestamp.now().isoformat()
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/airport/<code>/weather', methods=['GET'])
def get_airport_weather(code):
    """
    Get current weather for airport
    
    Args:
        code: Airport IATA code
    
    Returns:
        Current weather data
    """
    try:
        weather = airport_data.get_weather(code.upper())
        
        if weather is None:
            return jsonify({
                'success': False,
                'error': f'Airport {code} not found'
            }), 404
        
        return jsonify({
            'success': True,
            'weather': weather
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/airport/<code>/congestion', methods=['GET'])
def get_airport_congestion(code):
    """
    Get congestion assessment for airport
    
    Query params:
        aircraft_count: Optional number of aircraft on ground
    
    Returns:
        Congestion risk assessment
    """
    try:
        aircraft_count = request.args.get('aircraft_count', type=int)
        congestion = airport_data.assess_airport_congestion(code.upper(), aircraft_count)
        
        return jsonify({
            'success': True,
            'congestion': congestion
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/airport/list', methods=['GET'])
def list_airports():
    """
    Get list of all available airports in database
    
    Returns:
        List of airport codes and names
    """
    try:
        airports_list = [
            {
                'code': code,
                'name': info['name'],
                'city': info['city'],
                'country': info['country'],
                'coordinates': [info['lat'], info['lon']]
            }
            for code, info in airport_data.airports.items()
        ]
        
        return jsonify({
            'success': True,
            'airports': sorted(airports_list, key=lambda x: x['code']),
            'count': len(airports_list)
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    # Load model on startup
    load_model()
    
    # Run server
    print("\n" + "="*70)
    print("🚀 Starting Air Traffic Intelligence API...")
    print("="*70)
    print("📡 Backend available at: http://localhost:5000")
    print("\n🔗 PREDICTION ENDPOINTS:")
    print("   - GET  /health   : Health check")
    print("   - POST /predict  : Make prediction")
    print("   - GET  /metrics  : Model metrics")
    print("\n🌍 AIRPORT DATA ENDPOINTS:")
    print("   - GET  /airport/<code>              : Airport info + weather + congestion")
    print("   - GET  /airport/<code>/weather     : Current weather")
    print("   - GET  /airport/<code>/congestion  : Congestion assessment")
    print("   - GET  /airports?codes=ATL,ORD,DFW : Compare multiple airports")
    print("   - GET  /airport/list                : List all available airports")
    print("\n📊 EXAMPLE REQUESTS:")
    print("   curl http://localhost:5000/airport/ATL")
    print("   curl http://localhost:5000/airports?codes=ATL,ORD,DFW,DEN,LAX")
    print("   curl 'http://localhost:5000/airport/ATL/congestion?aircraft_count=20'")
    print("\n" + "="*70 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=True)
