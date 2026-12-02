# VISION HUD — Windows Installer (PowerShell)
# Usage: powershell -ExecutionPolicy Bypass -File .\install.ps1

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host "  VISION HUD - Real-Time Analytics Platform Installer" -ForegroundColor Cyan
Write-Host "=====================================================" -ForegroundColor Cyan

# 1. Check Python 3.10+ (3.11 recommended)
Write-Host "`n[1/5] Checking Python installation..." -ForegroundColor Yellow
$pythonCmd = $null
foreach ($cand in @("py -3.11", "python")) {
    try {
        $verOut = Invoke-Expression "$cand --version" 2>&1
        if ($verOut -match "Python 3\.(\d+)") {
            $minor = [int]$Matches[1]
            if ($minor -ge 10) {
                $pythonCmd = $cand
                Write-Host "  Found: $verOut ($cand)" -ForegroundColor Green
                break
            }
        }
    } catch {}
}

if (-not $pythonCmd) {
    Write-Host "  ERROR: Python 3.11 is required. Download from https://www.python.org/downloads/" -ForegroundColor Red
    exit 1
}

# 2. Create virtual environment
$VenvDir = Join-Path $ProjectRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$VenvPip = Join-Path $VenvDir "Scripts\pip.exe"

Write-Host "`n[2/5] Setting up virtual environment (.venv)..." -ForegroundColor Yellow
if (-not (Test-Path $VenvPython)) {
    Invoke-Expression "$pythonCmd -m venv `"$VenvDir`""
    Write-Host "  Virtual environment created." -ForegroundColor Green
} else {
    Write-Host "  Existing .venv detected." -ForegroundColor Green
}

& $VenvPython -m pip install --upgrade pip wheel setuptools

# 3. Check NVIDIA CUDA availability
Write-Host "`n[3/5] Detecting GPU / CUDA environment..." -ForegroundColor Yellow
$hasNvidia = $false
try {
    $smi = & nvidia-smi 2>&1
    if ($LASTEXITCODE -eq 0) {
        $hasNvidia = $true
        Write-Host "  NVIDIA GPU detected via nvidia-smi." -ForegroundColor Green
    }
} catch {
    Write-Host "  No NVIDIA GPU driver detected. CPU mode will be configured." -ForegroundColor DarkYellow
}

# 4. Install dependencies
Write-Host "`n[4/5] Installing Python dependencies..." -ForegroundColor Yellow
$useGpu = $false
if ($hasNvidia) {
    $choice = Read-Host "  Install CUDA GPU-accelerated PyTorch? [Y/n]"
    if ($choice -eq "" -or $choice -match "^[Yy]") {
        $useGpu = $true
    }
}

if ($useGpu) {
    Write-Host "  Installing CUDA PyTorch wheels and NVML monitoring..." -ForegroundColor Cyan
    & $VenvPip install -r (Join-Path $ProjectRoot "requirements-gpu.txt")
    # Install remaining non-torch packages from requirements.txt so CPU torch isn't downloaded
    $nonTorchReqs = Get-Content (Join-Path $ProjectRoot "requirements.txt") | Where-Object {
        $_ -notmatch "^torch(=|=|$)" -and $_ -notmatch "^torchvision(=|=|$)" -and $_ -notmatch "^#" -and $_.Trim() -ne ""
    }
    if ($nonTorchReqs) {
        & $VenvPip install @nonTorchReqs
    }
} else {
    & $VenvPip install -r (Join-Path $ProjectRoot "requirements.txt")
}

# 5. Pre-download YOLOv8n model into models/
Write-Host "`n[5/5] Verifying default YOLOv8n model..." -ForegroundColor Yellow
try {
    & $VenvPython -c "import os; os.makedirs('models', exist_ok=True); from ultralytics import YOLO; YOLO('yolov8n.pt'); print('Model yolov8n.pt ready.')"
    if (Test-Path "yolov8n.pt") {
        Move-Item -Force "yolov8n.pt" (Join-Path $ProjectRoot "models\yolov8n.pt") -ErrorAction SilentlyContinue
    }
} catch {
    Write-Host "  Warning: Could not pre-download yolov8n.pt (check internet connection). It will download on first run." -ForegroundColor DarkYellow
}

Write-Host "`n=====================================================" -ForegroundColor Green
Write-Host "  Installation complete! Run .\run.bat to launch." -ForegroundColor Green
Write-Host "=====================================================" -ForegroundColor Green
