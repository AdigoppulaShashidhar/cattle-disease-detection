# ============================================================================
# Veterinary Diagnostics Web Application - One-Click Startup Script
# ============================================================================
# This script automatically sets up and runs the complete web application
# including both the FastAPI backend and React frontend servers.
# ============================================================================

# Set error handling
$ErrorActionPreference = "Stop"

# Get the script directory (project root)
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Veterinary Diagnostics Web App" -ForegroundColor Cyan
Write-Host "  One-Click Startup Script" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# ============================================================================
# STEP 1: Check Prerequisites
# ============================================================================
Write-Host "[1/6] Checking prerequisites..." -ForegroundColor Yellow

# Check Python
try {
    $pythonVersion = python --version 2>&1
    Write-Host "  [OK] Python found: $pythonVersion" -ForegroundColor Green
}
catch {
    Write-Host "  [ERROR] Python not found! Please install Python 3.8+" -ForegroundColor Red
    exit 1
}

# Check Node.js
try {
    $nodeVersion = node --version 2>&1
    Write-Host "  [OK] Node.js found: $nodeVersion" -ForegroundColor Green
}
catch {
    Write-Host "  [ERROR] Node.js not found! Please install Node.js 16+" -ForegroundColor Red
    exit 1
}

# Check npm
try {
    $npmVersion = npm --version 2>&1
    Write-Host "  [OK] npm found: v$npmVersion" -ForegroundColor Green
}
catch {
    Write-Host "  [ERROR] npm not found!" -ForegroundColor Red
    exit 1
}

# ============================================================================
# STEP 2: Install Backend Dependencies
# ============================================================================
Write-Host ""
Write-Host "[2/6] Setting up backend..." -ForegroundColor Yellow

$backendPath = Join-Path $ProjectRoot "web_app\backend"
Set-Location $backendPath

# Check if backend requirements are installed
Write-Host "  Installing Python dependencies..." -ForegroundColor Gray
pip install -q -r requirements.txt
if ($LASTEXITCODE -eq 0) {
    Write-Host "  [OK] Backend dependencies installed" -ForegroundColor Green
}
else {
    Write-Host "  [ERROR] Failed to install backend dependencies" -ForegroundColor Red
    exit 1
}

# ============================================================================
# STEP 3: Install Frontend Dependencies
# ============================================================================
Write-Host ""
Write-Host "[3/6] Setting up frontend..." -ForegroundColor Yellow

$frontendPath = Join-Path $ProjectRoot "web_app\frontend"
Set-Location $frontendPath

# Check if node_modules exists
if (-not (Test-Path "node_modules")) {
    Write-Host "  Installing Node.js dependencies (this may take a few minutes)..." -ForegroundColor Gray
    npm install --silent
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  [OK] Frontend dependencies installed" -ForegroundColor Green
    }
    else {
        Write-Host "  [ERROR] Failed to install frontend dependencies" -ForegroundColor Red
        exit 1
    }
}
else {
    Write-Host "  [OK] Frontend dependencies already installed" -ForegroundColor Green
}

# ============================================================================
# STEP 4: Start Backend Server
# ============================================================================
Write-Host ""
Write-Host "[4/6] Starting backend server..." -ForegroundColor Yellow

Set-Location $backendPath

# Start backend in a new PowerShell window
$backendArgs = @(
    "-NoExit"
    "-Command"
    "cd '$backendPath'; Write-Host 'Backend Server Starting...' -ForegroundColor Cyan; Write-Host 'URL: http://localhost:8000' -ForegroundColor Green; python run_server.py"
)
$backendJob = Start-Process powershell -ArgumentList $backendArgs -PassThru
Write-Host "  [OK] Backend server starting (PID: $($backendJob.Id))..." -ForegroundColor Green

# Wait for backend to start
Write-Host "  Waiting for backend to initialize..." -ForegroundColor Gray
Start-Sleep -Seconds 3

# ============================================================================
# STEP 5: Start Frontend Server
# ============================================================================
Write-Host ""
Write-Host "[5/6] Starting frontend server..." -ForegroundColor Yellow

Set-Location $frontendPath

# Start frontend in a new PowerShell window
$frontendArgs = @(
    "-NoExit"
    "-Command"
    "cd '$frontendPath'; Write-Host 'Frontend Server Starting...' -ForegroundColor Cyan; Write-Host 'URL: http://localhost:5173' -ForegroundColor Green; npm run dev"
)
$frontendJob = Start-Process powershell -ArgumentList $frontendArgs -PassThru
Write-Host "  [OK] Frontend server starting (PID: $($frontendJob.Id))..." -ForegroundColor Green

# Wait for frontend to start
Write-Host "  Waiting for frontend to initialize..." -ForegroundColor Gray
Start-Sleep -Seconds 5

# ============================================================================
# STEP 6: Launch Browser
# ============================================================================
Write-Host ""
Write-Host "[6/6] Opening application in browser..." -ForegroundColor Yellow

# Wait a bit more to ensure servers are ready
Start-Sleep -Seconds 2

# Open browser
Start-Process "http://localhost:5173"
Write-Host "  [OK] Browser opened" -ForegroundColor Green

# ============================================================================
# Final Instructions
# ============================================================================
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Application Started Successfully!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Backend Server:  http://localhost:8000" -ForegroundColor White
Write-Host "Frontend App:    http://localhost:5173" -ForegroundColor White
Write-Host "API Docs:        http://localhost:8000/docs" -ForegroundColor White
Write-Host ""
Write-Host "Usage Instructions:" -ForegroundColor Yellow
Write-Host "  1. Sign up for a new account" -ForegroundColor Gray
Write-Host "  2. Log in with your credentials" -ForegroundColor Gray
Write-Host "  3. Upload a cattle image for diagnosis" -ForegroundColor Gray
Write-Host "  4. View the disease prediction results" -ForegroundColor Gray
Write-Host ""
Write-Host "To stop the servers:" -ForegroundColor Yellow
Write-Host "  - Close the backend and frontend PowerShell windows" -ForegroundColor Gray
Write-Host "  - Or press Ctrl+C in each window" -ForegroundColor Gray
Write-Host ""
Write-Host "Press any key to exit this window..." -ForegroundColor Cyan
$null = $Host.UI.RawUI.ReadKey('NoEcho,IncludeKeyDown')
