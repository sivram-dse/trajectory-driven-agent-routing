"""Central configuration (proposal sections 5.2, 5.3, 5.5-5.7, 8). All constants live here."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    seed: int = 42
    # sampling (5.2)
    n_main: int = 1200
    n_pilot: int = 50
    min_viable: int = 900
    # model / decoding (5.3)
    model: str = "qwen2.5:3b-instruct-q4_K_M"
    ollama_url: str = "http://localhost:11434"
    temperature: float = 0.0
    timeout_s: float = 120.0
    prompt_version: str = "v2"  # v2: agent parsing/composer fixes D-029, D-031
    # workflow limits (5.3)
    p1_max_tool_steps: int = 4
    p2_max_subquestions: int = 3
    search_k: int = 3
    # features / router (5.5, 5.6)
    window_choices: tuple = (10, 20, 50)
    default_window: int = 20
    lambda_grid: tuple = (0.0, 0.1, 0.25, 0.5, 1.0)
    mu_grid: tuple = (0.0, 0.1, 0.25, 0.5, 1.0)
    success_f1: float = 0.5
    # Fixed reference prices used to EVALUATE every policy and to choose the router's routing weights (D-017)
    ref_lambda: float = 0.25
    ref_mu: float = 0.25
    tree_max_depth: int = 4
    # splits (8)
    split: tuple = (0.6, 0.2, 0.2)
    # evaluation (8)
    n_bootstrap: int = 10_000
    # paths
    data_dir: Path = ROOT / "data"
    results_dir: Path = ROOT / "results"


CFG = Config()
