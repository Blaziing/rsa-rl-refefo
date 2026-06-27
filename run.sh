#!/bin/bash

# RSA-RL REFEFO Launcher Script for Linux
# This script automatically manages the virtual environment and runs the app.

# Stop on errors
set -e

# Get the directory of this script to ensure relative paths work from anywhere
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

VENV_DIR="venv"

# Create virtual environment if it doesn't exist
if [ ! -d "$VENV_DIR" ]; then
    echo "=============================================="
    echo "Creating virtual environment in $VENV_DIR..."
    echo "=============================================="
    python3 -m venv "$VENV_DIR"
    
    echo "=============================================="
    echo "Installing requirements from requirements.txt..."
    echo "=============================================="
    ./"$VENV_DIR"/bin/pip install --upgrade pip
    ./"$VENV_DIR"/bin/pip install -r requirements.txt
fi

# Run the app directly using the venv python interpreter
echo "=============================================="
echo "Starting RSA-RL REFEFO Demo..."
echo "=============================================="
./"$VENV_DIR"/bin/python run_demo.py "$@"
