# Windows setup

```powershell
cd D:\Dissertation-router
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m pytest -q
python scripts/health_check.py --mode demo
```
Or run `.\scripts\setup_windows.ps1`, which executes the same steps and stops at the first error. It tries `py -3.11`, then `py -3`, then `python` on PATH, and uses the first one that is >= 3.11 (so it works when the `py` launcher has no registered Python but `python` is on PATH).
Python 3.11 is the project target; any newer Python (3.12, 3.13) is accepted by the health check as long as dependencies install.
If `py -3.11` is not installed, use `py -3.12 -m venv .venv` (or whichever >= 3.11 you have).

Note: the PowerShell script was first run by you and failed on `py -3.11` (no Python registered with the launcher); it was then changed to fall back as above. That revised version has NOT been run by the assistant.

## Ollama (real pilot only)
1. Install Ollama for Windows, then in another terminal: `ollama serve` (the desktop app also serves it).
2. `ollama pull qwen2.5:3b-instruct-q4_K_M` (the tag in `src/router/config.py`; check `ollama list` and change the config if your tag differs).
3. `python scripts/health_check.py --mode real-pilot --data data\hotpot_train_v1.1.json`

## Health-check modes
| Mode | Needs | Does NOT need |
|---|---|---|
| `demo` | Python >= 3.11, numpy/pandas/sklearn/matplotlib/requests, demo corpus | dataset, Ollama, spaCy (regex fallback, labelled) |
| `real-pilot` | + rank-bm25, spaCy, en_core_web_sm, HotpotQA file, Ollama reachable, model installed | trajectory files (collection creates them) |
| `real-main` | `real-pilot` + complete, metadata-consistent pilot trajectories | main file (absent = will be created; present = resumed) |
| `real-experiment --scope pilot\|main` | HotpotQA file, spaCy, validated trajectories (pilot; or pilot + main with >= 900 complete tasks) | Ollama |
