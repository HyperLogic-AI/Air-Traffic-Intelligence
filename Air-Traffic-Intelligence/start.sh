#!/bin/bash
# 🚀 Air Traffic Intelligence - ONE-CLICK STARTUP (Unix/Mac/Linux)

echo ""
echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║                                                               ║"
echo "║     🚀 Air Traffic Intelligence - Startup Bot 🚀             ║"
echo "║                                                               ║"
echo "║            Starting API + UI + Dashboard...                  ║"
echo "║                                                               ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
echo ""

# بررسی Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 not found. Please install Python 3.8+"
    exit 1
fi

echo "✓ Python3 found: $(python3 --version)"
echo ""

# اجرای startup.py
python3 startup.py
