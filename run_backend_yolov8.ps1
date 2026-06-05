$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:YOLO_CONFIG_DIR = Join-Path $ProjectRoot "data\ultralytics_config"
New-Item -ItemType Directory -Force -Path $env:YOLO_CONFIG_DIR | Out-Null

Set-Location $ProjectRoot
& "F:\jisuanji\rgzn\envs\yolov8\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
