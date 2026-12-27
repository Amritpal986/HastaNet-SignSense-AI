#!/bin/bash
set -e

PROJECT_DIR="/Users/amritpalkaurdhillon/Desktop/project_sign_laguage"
PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
APP_FILE="$PROJECT_DIR/UI_Sign_project/app.py"
LOG_FILE="$PROJECT_DIR/UI_Sign_project/server.log"

if ! curl -s -o /dev/null http://127.0.0.1:5050/health; then
  echo "Starting SignSense AI Enterprise Suite on http://127.0.0.1:5050 ..."
  nohup "$PYTHON_BIN" "$APP_FILE" > "$LOG_FILE" 2>&1 &
  for i in $(seq 1 30); do
    if curl -s -o /dev/null http://127.0.0.1:5050/health; then
      break
    fi
    sleep 1
  done
fi

open "http://127.0.0.1:5050"

