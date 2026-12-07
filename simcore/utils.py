"""实验公共工具：运行目录、随机数、数据落盘。"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "runs"


def new_run_dir(project: str, tag: str = "") -> Path:
    ts = time.strftime("%Y%m%d-%H%M%S")
    name = f"{project}{'-' + tag if tag else ''}-{ts}"
    d = RUNS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_df(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def save_json(obj, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def rng(seed: int = 42) -> random.Random:
    return random.Random(seed)


def nprng(seed: int = 42) -> np.random.Generator:
    return np.random.default_rng(seed)


def env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)
