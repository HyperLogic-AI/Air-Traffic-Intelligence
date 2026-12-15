"""
Air Traffic Intelligence - Main Entry Point
Run training, testing, API server, or UI
"""
import argparse
import sys
import os
import subprocess
import webbrowser
import time

def start_api():
    """Start Flask API server"""
    print("🚀 Starting Backend API...")
    api_path = os.path.join(os.path.dirname(__file__), 'api', 'app.py')
    subprocess.run([sys.executable, api_path])

def start_ui():
    """Start UI server"""
    print("🌐 Starting UI Server...")
    import http.server
    import socketserver
    
    ui_dir = os.path.join(os.path.dirname(__file__), 'ui')
    os.chdir(ui_dir)
    
    PORT = 8000
    Handler = http.server.SimpleHTTPRequestHandler
    
    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        print(f"✓ UI Server running at: http://localhost:{PORT}")
        print(f"✓ Open: http://localhost:{PORT}/index.html")
        webbrowser.open(f"http://localhost:{PORT}/index.html")
        httpd.serve_forever()

def start_full_stack():
    """Start both API and UI"""
    print("🚀 Starting Full Stack (API + UI)...")
    print("\n" + "="*60)
    print("IMPORTANT: Run these commands in separate terminals:")
    print("="*60)
    print("\n📡 Terminal 1 - Start Backend API:")
    print("   python run.py api")
    print("\n🌐 Terminal 2 - Start UI Server:")
    print("   python run.py ui")
    print("\n" + "="*60)
    print("\nOr use the following commands:")
    print("="*60)
    
    # On Linux/Mac, we can use & to background processes
    if os.name != 'nt':
        print("\n# Start backend in background")
        print("python run.py api &")
        print("\n# Start UI")
        print("python run.py ui")
    else:
        print("\n# Windows: Use separate Command Prompt windows")
        print("start cmd /k python run.py api")
        print("start cmd /k python run.py ui")

def train_model():
    """Train the model"""
    print("🤖 Starting Model Training...")
    from train_production import train_pipeline
    
    train_pipeline(
        data_path="data/T_ONTIME_MARKETING_20261128_150151.zip",
        model_dir="models",
        report_dir="reports",
        weather_path="data/weather_jan2026_top30.csv",
        threshold=25.0,
        sample_size=200000  # Use 200k sample for efficiency
    )

def test_model():
    """Test the model"""
    print("📊 Testing Model...")
    from test import evaluate_model
    
    evaluate_model(
        data_path="data/T_ONTIME_MARKETING_20261128_150151.zip",
        model_path="models/taxi_out_ensemble_2026_final.joblib",
        report_dir="reports",
        weather_path="data/weather_jan2026_top30.csv"
    )

def main():
    parser = argparse.ArgumentParser(
        description="Air Traffic Intelligence - Taxi-Out Time Prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py train          # Train the model
  python run.py test           # Test the model
  python run.py api            # Start backend API server
  python run.py ui             # Start UI server
  python run.py full           # Show instructions for full stack
  
Full Stack Setup:
  Terminal 1: python run.py api
  Terminal 2: python run.py ui
  Then open: http://localhost:8000/index.html
        """
    )
    
    parser.add_argument(
        'mode',
        nargs='?',
        default='ui',
        choices=['train', 'test', 'api', 'ui', 'full'],
        help='Operation mode (default: ui)'
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("🛫 Air Traffic Intelligence - Challenge 15")
    print("   Intelligent Taxi-Out Time Prediction System")
    print("="*60 + "\n")
    
    if args.mode == 'train':
        train_model()
    elif args.mode == 'test':
        test_model()
    elif args.mode == 'api':
        start_api()
    elif args.mode == 'ui':
        start_ui()
    elif args.mode == 'full':
        start_full_stack()

if __name__ == "__main__":
    main()
