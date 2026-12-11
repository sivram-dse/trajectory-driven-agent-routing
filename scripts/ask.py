"""Ask the router a question (live demo).  See `python scripts/ask.py --help`.

  python scripts/train_router.py                       # once: trains the demo router (synthetic trajectories)
  python scripts/ask.py --query "Which was completed first, the Eiffel Tower or the Statue of Liberty?"
  python scripts/ask.py --query "..." --cold-start     # no history yet
  python scripts/ask.py --query "..." --compare-all    # also run the other two workflows (demo only)
  python scripts/ask.py --llm mock --query "..."       # dry run without Ollama (placeholder answers)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import os
os.chdir(ROOT)
from router.serve import main

main()
