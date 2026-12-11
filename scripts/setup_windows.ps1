# Windows setup for the dissertation router. Run from the repo root in PowerShell:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass     # only if activation is blocked
#   .\scripts\setup_windows.ps1
# Picks the first Python >= 3.11 it can find: `py -3.11`, `py -3`, then `python` on PATH. Stops at the first error.
$ErrorActionPreference = "Stop"

function Find-Python {
    $candidates = @(@("py", "-3.11"), @("py", "-3"), @("python"))
    foreach ($c in $candidates) {
        try {
            $exe = $c[0]; $rest = @($c | Select-Object -Skip 1)
            $out = & $exe @rest -c "import sys; print(sys.version_info[0], sys.version_info[1])" 2>$null
            if ($LASTEXITCODE -eq 0 -and $out) {
                $v = ($out | Select-Object -First 1).Trim().Split(" ")
                if ([int]$v[0] -eq 3 -and [int]$v[1] -ge 11) { return ,$c }
            }
        } catch { }
    }
    return $null
}

if (-not (Test-Path ".venv")) {
    $py = Find-Python
    if (-not $py) {
        Write-Error "No Python >= 3.11 found (tried: py -3.11, py -3, python). Install Python 3.11+ from python.org (tick 'Add to PATH'), then re-run."
        exit 1
    }
    $exe = $py[0]; $rest = @($py | Select-Object -Skip 1)
    Write-Host "Using: $($py -join ' ')"
    & $exe @rest -m venv .venv
}
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m pytest -q
python scripts/health_check.py --mode demo
Write-Host "`nSetup complete (venv: .venv). Next: python scripts/train_router.py --source synthetic ; python scripts/chat_ui.py"
Write-Host "Real pilot additionally needs Ollama (https://ollama.com), 'ollama pull qwen2.5:3b-instruct-q4_K_M' and the HotpotQA file."
