param(
    [ValidateSet("web", "train", "predict")]
    [string]$Mode = "web",
    [string]$Game = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonDir = Join-Path $ProjectRoot ".runtime\python-embed"
$PythonExe = Join-Path $PythonDir "python.exe"

if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "Python portable tidak ditemukan: $PythonExe"
}

Set-Location -LiteralPath $ProjectRoot
$env:Path = "$PythonDir;$(Join-Path $PythonDir 'Scripts');$env:Path"
$env:PYTHONIOENCODING = "utf-8"
$env:MPLCONFIGDIR = Join-Path $ProjectRoot ".runtime\matplotlib"

switch ($Mode) {
    "web" {
        & $PythonExe -m uvicorn GAME_PREDICTION.app:app --app-dir $ProjectRoot --host 127.0.0.1 --port 8000
    }
    "train" {
        & $PythonExe (Join-Path $ProjectRoot "01_train.py") --input (Join-Path $ProjectRoot "dataset_steam\ml_ready_dataset.csv")
    }
    "predict" {
        if ([string]::IsNullOrWhiteSpace($Game)) {
            throw 'Untuk prediksi, isi nama game: .\run_project.ps1 -Mode predict -Game "Terraria"'
        }
        & $PythonExe (Join-Path $ProjectRoot "02_predict.py") --game $Game --no-plot
    }
}

if ($LASTEXITCODE -ne 0) {
    throw "Perintah proyek gagal dengan exit code $LASTEXITCODE"
}
