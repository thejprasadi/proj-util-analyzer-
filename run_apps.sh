#!/bin/bash

# Script to run both Streamlit app and main.py with virtual environment activation

echo "Starting Project Predictive Analyzer..."

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Virtual environment not found. Creating one..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install requirements if they exist
if [ -f "requirements.txt" ]; then
    echo "Installing requirements..."
    pip install -r requirements.txt
fi

# Install common dependencies if not already installed
echo "Checking dependencies..."
pip install streamlit pandas matplotlib numpy openai python-dotenv

# Change to PTS directory
cd PTS

# Start Streamlit app in background
echo "Starting Streamlit app..."
streamlit run app.py --server.port 8501 --server.address 0.0.0.0 &

# Wait a moment for Streamlit to start
sleep 3

# Start main.py in background
echo "Starting main.py..."
python main.py &

# Wait a moment for main.py to start
sleep 2

echo "Both applications are now running!"
echo "Streamlit app: http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop both applications"

# Wait for user to stop the script
wait 