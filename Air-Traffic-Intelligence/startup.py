#!/usr/bin/env python3
"""
🚀 Air Traffic Intelligence - ONE-CLICK STARTUP
Automatically starts API + UI and opens dashboard in browser
"""

import os
import sys
import time
import webbrowser
import subprocess
import threading
import socket
from pathlib import Path

# رنگ‌های terminal
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    END = '\033[0m'
    BOLD = '\033[1m'

def print_header():
    """چاپ header شروع"""
    print(f"""
{Colors.CYAN}{Colors.BOLD}
╔═══════════════════════════════════════════════════════════════╗
║                                                               ║
║     🚀 Air Traffic Intelligence - Startup Bot 🚀             ║
║                                                               ║
║            Starting API + UI + Dashboard...                  ║
║                                                               ║
╚═══════════════════════════════════════════════════════════════╝
{Colors.END}
    """)

def check_port(port):
    """بررسی آیا port خالی است"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    result = sock.connect_ex(('127.0.0.1', port))
    sock.close()
    return result != 0

def wait_for_server(port, timeout=30):
    """منتظر باشد تا server آماده شود"""
    start = time.time()
    while time.time() - start < timeout:
        if not check_port(port):
            return True
        time.sleep(0.5)
    return False

def start_api():
    """شروع Flask API"""
    print(f"{Colors.BLUE}[1/3]{Colors.END} Starting Backend API on port 5000...")
    
    # بررسی port
    if not check_port(5000):
        print(f"{Colors.YELLOW}⚠️  Port 5000 already in use, skipping API start{Colors.END}")
        return
    
    try:
        # شروع Flask app
        from api.app import app
        thread = threading.Thread(
            target=lambda: app.run(
                host='127.0.0.1',
                port=5000,
                debug=False,
                use_reloader=False
            ),
            daemon=True
        )
        thread.start()
        
        # منتظر باشد API آماده شود
        if wait_for_server(5000):
            print(f"{Colors.GREEN}✓ API running at http://127.0.0.1:5000{Colors.END}")
            return True
        else:
            print(f"{Colors.RED}✗ API failed to start{Colors.END}")
            return False
    except Exception as e:
        print(f"{Colors.RED}✗ Error starting API: {e}{Colors.END}")
        return False

def start_ui():
    """شروع UI Server"""
    print(f"{Colors.BLUE}[2/3]{Colors.END} Starting UI Server on port 8000...")
    
    ui_path = Path(__file__).parent / 'ui'
    
    try:
        # شروع HTTP server برای UI
        thread = threading.Thread(
            target=lambda: os.system(
                f'cd {ui_path} && python -m http.server 8000 --bind 127.0.0.1'
            ),
            daemon=True
        )
        thread.start()
        time.sleep(2)  # منتظر باشد server شروع شود
        print(f"{Colors.GREEN}✓ UI running at http://127.0.0.1:8000{Colors.END}")
        return True
    except Exception as e:
        print(f"{Colors.RED}✗ Error starting UI: {e}{Colors.END}")
        return False

def open_browser():
    """براوزر را باز کن"""
    print(f"{Colors.BLUE}[3/3]{Colors.END} Opening Dashboard in browser...")
    time.sleep(2)  # منتظر باشد servers آماده شوند
    
    try:
        webbrowser.open('http://127.0.0.1:8000')
        print(f"{Colors.GREEN}✓ Dashboard opened at http://127.0.0.1:8000{Colors.END}")
        return True
    except Exception as e:
        print(f"{Colors.YELLOW}⚠️  Could not auto-open browser: {e}{Colors.END}")
        print(f"{Colors.CYAN}📱 Open manually: http://127.0.0.1:8000{Colors.END}")
        return False

def print_summary():
    """چاپ خلاصه شروع"""
    print(f"""
{Colors.GREEN}{Colors.BOLD}
╔═══════════════════════════════════════════════════════════════╗
║                 ✅ SYSTEM READY!                             ║
╚═══════════════════════════════════════════════════════════════╝
{Colors.END}

{Colors.CYAN}📱 Dashboard:{Colors.END}     http://127.0.0.1:8000
{Colors.CYAN}⚙️  API Backend:{Colors.END}  http://127.0.0.1:5000
{Colors.CYAN}📊 Health Check:{Colors.END}  http://127.0.0.1:5000/health

{Colors.YELLOW}💡 Tips:{Colors.END}
   • Press Ctrl+C to stop all services
   • Use Chrome/Firefox for best experience
   • API endpoints available at /health, /predict, /metrics
   • Upload CSV files to test predictions

{Colors.CYAN}📚 Documentation:{Colors.END}
   • README.md - Project overview
   • QUICK_START.md - Quick reference
   • PRESENTATION_AND_RUNBOOK.md - Full guide

{Colors.GREEN}Happy Testing! 🎉{Colors.END}
    """)

def main():
    """اجرای اصلی"""
    print_header()
    
    try:
        # شروع API
        api_ok = start_api()
        time.sleep(1)
        
        # شروع UI
        ui_ok = start_ui()
        time.sleep(1)
        
        # باز کردن browser
        open_browser()
        
        # چاپ خلاصه
        print_summary()
        
        # منتظر باشد (Ctrl+C برای خروج)
        print(f"{Colors.YELLOW}Waiting for services... (Press Ctrl+C to stop){Colors.END}\n")
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print(f"\n{Colors.YELLOW}🛑 Shutting down...{Colors.END}")
        sys.exit(0)
    except Exception as e:
        print(f"{Colors.RED}❌ Error: {e}{Colors.END}")
        sys.exit(1)

if __name__ == '__main__':
    main()
