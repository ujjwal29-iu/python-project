#!/bin/bash
echo "=== ScoreForge Setup ==="
pip install -r requirements.txt

echo ""
echo "=== Generating Dataset ==="
python3 generate_data.py

echo ""
echo "=== Training Models ==="
python3 -m src.components.model_trainer

echo ""
echo "=== Starting App ==="
echo "Open http://localhost:5000 in your browser"
python3 app.py
